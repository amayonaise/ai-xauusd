"""Read-only diagnostic script to verify MetaTrader 5 connection, symbols, spread, and history."""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import MetaTrader5 as mt5
import pandas as pd

TRADE_MODE_MAP = {
    mt5.ACCOUNT_TRADE_MODE_DEMO: "DEMO",
    mt5.ACCOUNT_TRADE_MODE_CONTEST: "CONTEST",
    mt5.ACCOUNT_TRADE_MODE_REAL: "REAL",
}

MACRO_KEYWORDS = (
    "DXY",
    "USDX",
    "DX",
    "US500",
    "SPX",
    "SP500",
    "US10",
    "USTEC",
    "NAS100",
    "VIX",
    "EURUSD",
    "USDJPY",
)

TIMEFRAMES = (
    ("M15", mt5.TIMEFRAME_M15),
    ("H1", mt5.TIMEFRAME_H1),
    ("H4", mt5.TIMEFRAME_H4),
    ("D1", mt5.TIMEFRAME_D1),
)


def pick_primary_gold_symbol(gold_symbols: list[str]) -> str | None:
    """Select the primary gold symbol by priority: exact XAUUSD, shortest XAUUSD*, then first match."""
    if not gold_symbols:
        return None
    upper_map = {s.upper(): s for s in gold_symbols}
    if "XAUUSD" in upper_map:
        return upper_map["XAUUSD"]
    xauusd_prefixed = sorted(
        (s for s in gold_symbols if s.upper().startswith("XAUUSD")),
        key=lambda s: (len(s), s),
    )
    if xauusd_prefixed:
        return xauusd_prefixed[0]
    return gold_symbols[0]


def fetch_history(symbol: str, timeframe: int) -> pd.DataFrame:
    """Fetch historical OHLCV rates with warmup fallback when copy_rates_range returns empty."""
    start = datetime(2015, 1, 1, tzinfo=timezone.utc)
    end = datetime.now(timezone.utc)
    rates = mt5.copy_rates_range(symbol, timeframe, start, end)
    if rates is None or len(rates) == 0:
        # Warm up history cache on fresh terminals before retrying or returning fallback bars.
        fallback = mt5.copy_rates_from_pos(symbol, timeframe, 0, 5000)
        rates = mt5.copy_rates_range(symbol, timeframe, start, end)
        if rates is None or len(rates) == 0:
            rates = fallback
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df


def print_terminal_and_account() -> None:
    """Print non-sensitive MT5 terminal and account status."""
    term = mt5.terminal_info()
    acc = mt5.account_info()

    print("=== MT5 TERMINAL & ACCOUNT ===")
    if term is not None:
        print(f"Terminal Name   : {term.name}")
        print(f"Company         : {term.company}")
        print(f"Build           : {term.build}")
        print(f"Connected       : {term.connected}")
        print(f"Terminal Algo   : {term.trade_allowed}")
    else:
        print("Terminal Info   : unavailable")

    if acc is not None:
        mode = TRADE_MODE_MAP.get(acc.trade_mode, f"UNKNOWN({acc.trade_mode})")
        print(f"Account Company : {acc.company}")
        print(f"Server          : {acc.server}")
        print(f"Trade Mode      : {mode}")
        print(f"Currency        : {acc.currency}")
        print(f"Leverage        : 1:{acc.leverage}")
        print(f"Trade Allowed   : {acc.trade_allowed}")
    else:
        print("Account Info    : unavailable (not logged into a trade account?)")


def main() -> int:
    if not mt5.initialize():
        print(f"ERROR: mt5.initialize() failed: {mt5.last_error()}", file=sys.stderr)
        return 1

    try:
        print_terminal_and_account()

        symbols = mt5.symbols_get()
        if symbols is None:
            print(f"\nERROR: mt5.symbols_get() failed: {mt5.last_error()}", file=sys.stderr)
            return 1

        all_names = [s.name for s in symbols]
        gold_symbols = sorted(
            s for s in all_names if "XAU" in s.upper() or "GOLD" in s.upper()
        )
        macro_symbols = sorted(
            s
            for s in all_names
            if any(kw in s.upper() for kw in MACRO_KEYWORDS)
        )

        print("\n=== AVAILABLE SYMBOLS ===")
        print(f"Total symbols   : {len(all_names)}")
        print(f"Gold symbols    : {gold_symbols if gold_symbols else 'None found'}")
        print(
            f"Macro symbols   : {macro_symbols[:40] if macro_symbols else 'None found'}"
            + (f" ... (+{len(macro_symbols) - 40} more)" if len(macro_symbols) > 40 else "")
        )

        primary = pick_primary_gold_symbol(gold_symbols)
        if primary is None:
            print("\nWARNING: No XAU/GOLD symbol found on this MT5 server.")
            return 0

        print(f"\n=== PRIMARY GOLD SYMBOL: {primary} ===")
        if not mt5.symbol_select(primary, True):
            print(f"WARNING: symbol_select({primary}, True) failed: {mt5.last_error()}")

        info = mt5.symbol_info(primary)
        tick = mt5.symbol_info_tick(primary)
        if info is not None and tick is not None:
            spread_usd = tick.ask - tick.bid
            spread_points = round(spread_usd / info.point) if info.point else 0
            print(f"Bid             : {tick.bid:.{info.digits}f}")
            print(f"Ask             : {tick.ask:.{info.digits}f}")
            print(f"Spread          : {spread_points} points ({spread_usd:.{info.digits}f} USD)")
            print(f"Digits / Point  : {info.digits} / {info.point}")
            print(f"Contract Size   : {info.trade_contract_size}")
            print(f"Volume Min/Step : {info.volume_min} / {info.volume_step}")
        else:
            print(f"Tick/Info unavailable: {mt5.last_error()}")

        print("\n=== HISTORICAL DATA DEPTH ===")
        h1_df = pd.DataFrame()
        for tf_name, tf_code in TIMEFRAMES:
            df = fetch_history(primary, tf_code)
            if tf_name == "H1":
                h1_df = df
            if df.empty:
                print(f"{tf_name:<4}: 0 bars (last_error={mt5.last_error()})")
            else:
                earliest = df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC")
                latest = df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC")
                print(f"{tf_name:<4}: {len(df):>7} bars | {earliest} -> {latest}")

        print("\n=== LAST 5 H1 CANDLES ===")
        if h1_df.empty:
            print("No H1 candles available.")
        else:
            cols = ["time", "open", "high", "low", "close", "tick_volume", "spread"]
            available_cols = [c for c in cols if c in h1_df.columns]
            print(h1_df[available_cols].tail(5).to_string(index=False))

        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
