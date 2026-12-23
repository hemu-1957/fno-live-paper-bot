import json
import os
import time
from datetime import datetime, timedelta, timezone

import gspread
import numpy as np
import pandas as pd
import requests
from google.oauth2.service_account import Credentials

# =========================
# CONFIG & ENVIRONMENT
# =========================
IST = timezone(timedelta(hours=5, minutes=30))
UPSTOX_TOKEN = os.environ["UPSTOX_ANALYTICS_TOKEN"].strip()
GSHEET_ID = os.environ["GSHEET_ID"].strip()
GOOGLE_CREDS_JSON = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"].strip()
BOT_MODE = os.environ.get("BOT_MODE", "auto").strip().lower()

UPSTOX_BASE = "https://api.upstox.com/v2"
HEADERS = {
    "Accept": "application/json",
    "Authorization": f"Bearer {UPSTOX_TOKEN}",
}

# Strategy Rules
MAX_INTRADAY_RANGE_PCT = 1.20
TARGET_CREDIT_PCT = 0.50      # Close when profit >= 50% of entry credit
STOP_LOSS_CREDIT_MULT = 1.00  # Close when loss >= 1.0x entry credit
MAX_HOLD_TRADING_DAYS = 7
MAX_OPEN_INDEX_PER_SYMBOL = 1
MAX_OPEN_STOCKS_TOTAL = 4
STOCK_MAX_BID_ASK_SPREAD_PCT = 8.0  # Skip illiquid stock option legs

# Upstox Instrument Keys
INDEX_UNIVERSE = {
    "NIFTY": {"key": "NSE_INDEX|Nifty 50", "lot_size": 65, "max_capital": 200000},
    "BANKNIFTY": {"key": "NSE_INDEX|Nifty Bank", "lot_size": 30, "max_capital": 200000},
}

# Optional stock watchlist (replace/add Upstox equity keys as needed)
STOCK_UNIVERSE = {
    "RELIANCE": {"key": "NSE_EQ|INE002A01018", "lot_size": 500},
    "ICICIBANK": {"key": "NSE_EQ|INE090A01021", "lot_size": 700},
    "INFY": {"key": "NSE_EQ|INE009A01021", "lot_size": 500},
    "COFORGE": {"key": "NSE_EQ|INE591G01025", "lot_size": 475},
    "HDFCBANK": {"key": "NSE_EQ|INE040A01034", "lot_size": 650},
    "TCS": {"key": "NSE_EQ|INE467B01029", "lot_size": 250},
    "SBIN": {"key": "NSE_EQ|INE062A01020", "lot_size": 750},
    "AXISBANK": {"key": "NSE_EQ|INE238A01034", "lot_size": 625},
    "KOTAKBANK": {"key": "NSE_EQ|INE237A01036", "lot_size": 2000},
    "BHARTIARTL": {"key": "NSE_EQ|INE397D01024", "lot_size": 475},
    "LT": {"key": "NSE_EQ|INE018A01030", "lot_size": 175},
    "ITC": {"key": "NSE_EQ|INE154A01025", "lot_size": 1975},
    "BAJFINANCE": {"key": "NSE_EQ|INE296A01032", "lot_size": 750},
    "SUNPHARMA": {"key": "NSE_EQ|INE044A01036", "lot_size": 350},
    "TITAN": {"key": "NSE_EQ|INE280A01028", "lot_size": 175},
}

LEDGER_COLUMNS = [
    "EntryDate",
    "Symbol",
    "AssetType",
    "StrategyType",
    "Expiry",
    "OptionType",
    "ShortStrike",
    "ShortEntryPrice",
    "LongStrike",
    "LongEntryPrice",
    "LotSize",
    "NumLots",
    "EntryNetCreditPts",
    "LastCheckedDate",
    "TradingDaysHeld",
    "CurrentCloseDebitPts",
    "UnrealizedOrRealizedPnL",
    "Status",
    "ExitDate",
    "ExitReason",
]


# =========================
# UPSTOX HTTP WITH 429 BACKOFF
# =========================
def upstox_get(path: str, params: dict | None = None, max_retries: int = 3) -> dict:
    url = f"{UPSTOX_BASE}{path}"
    for attempt in range(max_retries):
        resp = requests.get(url, headers=HEADERS, params=params, timeout=20)
        if resp.status_code == 429:
            wait = 2 ** (attempt + 1)
            print(f"[429 Rate Limit] Sleeping {wait}s before retry ({attempt + 1}/{max_retries})...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Upstox API failed after {max_retries} retries: {url}")


def get_daily_candles(instrument_key: str, lookback_days: int = 120) -> pd.DataFrame:
    to_date = datetime.now(IST).strftime("%Y-%m-%d")
    from_date = (datetime.now(IST) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    data = upstox_get(f"/historical-candle/{instrument_key}/day/{to_date}/{from_date}")
    candles = data.get("data", {}).get("candles", [])
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(
        candles,
        columns=["Timestamp", "Open", "High", "Low", "Close", "Volume", "OI"],
    )
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    return df


def compute_indicators(df: pd.DataFrame) -> dict:
    close = df["Close"].astype(float)
    sma50 = close.rolling(50).mean().iloc[-1]

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi14 = (100 - (100 / (1 + rs))).iloc[-1]

    last = df.iloc[-1]
    intraday_range_pct = ((float(last["High"]) - float(last["Low"])) / float(last["Open"])) * 100.0
    return {
        "spot": float(last["Close"]),
        "sma50": float(sma50),
        "rsi14": float(rsi14),
        "intraday_range_pct": float(intraday_range_pct),
    }


def get_nearest_monthly_expiry(instrument_key: str) -> str | None:
    data = upstox_get("/option/contract", params={"instrument_key": instrument_key})
    contracts = data.get("data", [])
    if not contracts:
        return None
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    expiries = sorted({c["expiry"] for c in contracts if c.get("expiry", "") >= today_str})
    # Pick expiry at least 14 days out if available, else furthest near-term
    for exp in expiries:
        if (datetime.strptime(exp, "%Y-%m-%d") - datetime.now(IST).replace(tzinfo=None)).days >= 14:
            return exp
    return expiries[-1] if expiries else None


def get_option_chain(instrument_key: str, expiry: str) -> list[dict]:
    data = upstox_get(
        "/option/chain",
        params={"instrument_key": instrument_key, "expiry_date": expiry},
    )
    return data.get("data", [])


def extract_bid_ask_mid(leg_data: dict) -> tuple[float, float, float]:
    md = leg_data.get("market_data", {}) or {}
    bid = float(md.get("bid_price") or 0.0)
    ask = float(md.get("ask_price") or 0.0)
    ltp = float(md.get("ltp") or 0.0)
    if bid > 0 and ask > 0:
        mid = (bid + ask) / 2.0
        spread_pct = ((ask - bid) / mid) * 100.0 if mid > 0 else 999.0
    else:
        mid = ltp
        spread_pct = 999.0
    return round(mid, 2), round(spread_pct, 2), ltp


# =========================
# GOOGLE SHEETS HELPERS
# =========================
def get_gsheet_client():
    creds_dict = json.loads(GOOGLE_CREDS_JSON)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    return gspread.authorize(creds)


def load_or_create_tab(wb, tab_name: str) -> tuple[gspread.Worksheet, pd.DataFrame]:
    try:
        ws = wb.worksheet(tab_name)
    except gspread.WorksheetNotFound:
        ws = wb.add_worksheet(title=tab_name, rows=500, cols=len(LEDGER_COLUMNS))
        ws.append_row(LEDGER_COLUMNS)

    records = ws.get_all_records()
    df = pd.DataFrame(records) if records else pd.DataFrame(columns=LEDGER_COLUMNS)
    for col in LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[LEDGER_COLUMNS].astype(object)
    return ws, df


def save_tab(ws: gspread.Worksheet, df: pd.DataFrame):
    ws.clear()
    rows = [LEDGER_COLUMNS] + df.fillna("").astype(str).values.tolist()
    ws.update(range_name="A1", values=rows)


# =========================
# EXIT CHECKER (OPEN TRADES)
# =========================
def check_open_exits(df: pd.DataFrame, universe: dict, asset_type: str, today_str: str) -> pd.DataFrame:
    if df.empty:
        return df

    open_mask = df["Status"].astype(str).str.upper() == "OPEN"
    for idx in df[open_mask].index:
        row = df.loc[idx]
        symbol = str(row["Symbol"])
        expiry = str(row["Expiry"])
        opt_type = str(row["OptionType"]).upper()
        short_k = float(row["ShortStrike"])
        long_k = float(row["LongStrike"])
        entry_cred = float(row["EntryNetCreditPts"])
        lot_size = int(float(row["LotSize"]))
        num_lots = int(float(row["NumLots"]))
        total_qty = lot_size * num_lots

        inst_key = universe.get(symbol, {}).get("key")
        if not inst_key:
            continue

        chain = get_option_chain(inst_key, expiry)
        side_key = "put_options" if opt_type == "PE" else "call_options"
        s_mid, l_mid = None, None
        for strike_row in chain:
            k = float(strike_row.get("strike_price", 0))
            if abs(k - short_k) < 0.01 and strike_row.get(side_key):
                s_mid, _, _ = extract_bid_ask_mid(strike_row[side_key])
            if abs(k - long_k) < 0.01 and strike_row.get(side_key):
                l_mid, _, _ = extract_bid_ask_mid(strike_row[side_key])

        if s_mid is None or l_mid is None:
            print(f"[{asset_type}] Skipping exit check for {symbol}: missing live quotes.")
            continue

        width = abs(short_k - long_k)
        close_debit = min(max(s_mid - l_mid, 0.0), width)
        net_pnl = (entry_cred - close_debit) * total_qty
        tgt_rs = entry_cred * TARGET_CREDIT_PCT * total_qty
        sl_rs = -entry_cred * STOP_LOSS_CREDIT_MULT * total_qty

        last_checked = str(row["LastCheckedDate"])
        days_held = int(float(row["TradingDaysHeld"] or 0))
        if last_checked != today_str:
            days_held += 1

        df.at[idx, "LastCheckedDate"] = today_str
        df.at[idx, "TradingDaysHeld"] = days_held
        df.at[idx, "CurrentCloseDebitPts"] = round(close_debit, 2)
        df.at[idx, "UnrealizedOrRealizedPnL"] = round(net_pnl, 0)

        if net_pnl >= tgt_rs:
            df.at[idx, "Status"] = "CLOSED"
            df.at[idx, "ExitDate"] = today_str
            df.at[idx, "ExitReason"] = "Target_50%_Credit"
        elif net_pnl <= sl_rs:
            df.at[idx, "Status"] = "CLOSED"
            df.at[idx, "ExitDate"] = today_str
            df.at[idx, "ExitReason"] = "StopLoss_1.0x_Credit"
        elif days_held >= MAX_HOLD_TRADING_DAYS:
            df.at[idx, "Status"] = "CLOSED"
            df.at[idx, "ExitDate"] = today_str
            df.at[idx, "ExitReason"] = "Time_Exit_7D"

    return df


# =========================
# ENTRY SCANNER (BULL PUT SPREAD EXAMPLE)
# =========================
def scan_bull_put_entries(df: pd.DataFrame, universe: dict, asset_type: str, today_str: str) -> pd.DataFrame:
    open_df = df[df["Status"].astype(str).str.upper() == "OPEN"] if not df.empty else pd.DataFrame()

    for symbol, cfg in universe.items():
        if asset_type == "INDEX":
            if not open_df.empty and (open_df["Symbol"] == symbol).sum() >= MAX_OPEN_INDEX_PER_SYMBOL:
                continue
        else:
            if len(open_df) >= MAX_OPEN_STOCKS_TOTAL:
                break
            if not open_df.empty and (open_df["Symbol"] == symbol).any():
                continue

        candles = get_daily_candles(cfg["key"])
        if len(candles) < 55:
            continue
        ind = compute_indicators(candles)

        # Core filter: Spot > SMA(50), RSI(14) 40-65, intraday range <= 1.20%
        if not (ind["spot"] > ind["sma50"] and 40.0 <= ind["rsi14"] <= 65.0 and ind["intraday_range_pct"] <= MAX_INTRADAY_RANGE_PCT):
            continue

        expiry = get_nearest_monthly_expiry(cfg["key"])
        if not expiry:
            continue
        chain = get_option_chain(cfg["key"], expiry)

        # Pick short PE around -0.25 delta (fallback: ~3% OTM) and long PE 2 strikes lower
        put_rows = []
        for row in chain:
            pe = row.get("put_options")
            if not pe:
                continue
            mid, spread_pct, _ = extract_bid_ask_mid(pe)
            greeks = pe.get("option_greeks", {}) or {}
            delta = float(greeks.get("delta") or 0.0)
            put_rows.append(
                {
                    "strike": float(row["strike_price"]),
                    "mid": mid,
                    "spread_pct": spread_pct,
                    "delta": delta,
                }
            )
        put_rows = sorted(put_rows, key=lambda x: x["strike"])
        otm_puts = [p for p in put_rows if p["strike"] < ind["spot"] and p["mid"] > 0]
        if len(otm_puts) < 3:
            continue

        short_leg = min(otm_puts, key=lambda p: abs(p["delta"] - (-0.25))) if any(p["delta"] != 0 for p in otm_puts) else otm_puts[-2]
        lower_puts = [p for p in otm_puts if p["strike"] < short_leg["strike"]]
        if not lower_puts:
            continue
        long_leg = lower_puts[-2] if len(lower_puts) >= 2 else lower_puts[-1]

        # Liquidity filter for stocks (skip wide Bid/Ask spreads)
        if asset_type == "STOCK":
            if short_leg["spread_pct"] > STOCK_MAX_BID_ASK_SPREAD_PCT or long_leg["spread_pct"] > STOCK_MAX_BID_ASK_SPREAD_PCT:
                print(f"[STOCK] Skipping {symbol}: wide Bid/Ask spread ({short_leg['spread_pct']}% / {long_leg['spread_pct']}%)")
                continue

        net_credit = round(short_leg["mid"] - long_leg["mid"], 2)
        if net_credit <= 0:
            continue

        new_row = {
            "EntryDate": today_str,
            "Symbol": symbol,
            "AssetType": asset_type,
            "StrategyType": "Bull_Put_Spread",
            "Expiry": expiry,
            "OptionType": "PE",
            "ShortStrike": short_leg["strike"],
            "ShortEntryPrice": short_leg["mid"],
            "LongStrike": long_leg["strike"],
            "LongEntryPrice": long_leg["mid"],
            "LotSize": cfg["lot_size"],
            "NumLots": 1,
            "EntryNetCreditPts": net_credit,
            "LastCheckedDate": today_str,
            "TradingDaysHeld": 0,
            "CurrentCloseDebitPts": net_credit,
            "UnrealizedOrRealizedPnL": 0,
            "Status": "OPEN",
            "ExitDate": "",
            "ExitReason": "",
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        print(f"[{asset_type}] OPENED {symbol} {short_leg['strike']}/{long_leg['strike']} PE @ {net_credit} credit")

    return df


def main():
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    print(f"=== Running live_paper_bot.py | Date: {today_str} | Mode: {BOT_MODE} ===")

    gc = get_gsheet_client()
    wb = gc.open_by_key(GSHEET_ID)

    for tab_name, universe, asset_type in [
        ("Index_Paper", INDEX_UNIVERSE, "INDEX"),
        ("Stock_Paper", STOCK_UNIVERSE, "STOCK"),
    ]:
        ws, df = load_or_create_tab(wb, tab_name)
        if BOT_MODE in ("auto", "exits_only"):
            df = check_open_exits(df, universe, asset_type, today_str)
        if BOT_MODE in ("auto", "scan_only"):
            df = scan_bull_put_entries(df, universe, asset_type, today_str)
        save_tab(ws, df)
        print(f"Updated Google Sheet tab: {tab_name} ({len(df)} total rows)")


if __name__ == "__main__":
    main()
