"""Cross-platform market data loader supporting MetaTrader 5 (Windows) and TwelveData REST API."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # type: ignore[assignment]


TIMEFRAME_DELTAS: dict[str, pd.Timedelta] = {
    "M15": pd.Timedelta(minutes=15),
    "H1": pd.Timedelta(hours=1),
    "H4": pd.Timedelta(hours=4),
    "D1": pd.Timedelta(days=1),
}


def _get_mt5_timeframe_code(tf_name: str) -> int:
    if mt5 is None:
        raise RuntimeError("MetaTrader5 package is not installed on this platform.")
    codes = {
        "M15": mt5.TIMEFRAME_M15,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    if tf_name not in codes:
        raise ValueError(f"Unsupported timeframe: {tf_name}")
    return codes[tf_name]


def normalize_time_column(df: pd.DataFrame, col: str = "time") -> pd.DataFrame:
    """Ensure a dataframe's timestamp column is sorted UTC nanosecond resolution."""
    out = df.copy()
    if pd.api.types.is_numeric_dtype(out[col]):
        out[col] = pd.to_datetime(out[col], unit="s", utc=True)
    else:
        out[col] = pd.to_datetime(out[col], utc=True)
    out[col] = out[col].astype("datetime64[ns, UTC]")
    out = out.sort_values(col).drop_duplicates(subset=[col], keep="last").reset_index(drop=True)
    return out


def fetch_mt5_rates(
    symbol: str,
    tf_name: str,
    count: int,
    drop_unclosed: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV bars from an already-initialized MetaTrader 5 session."""
    if mt5 is None:
        raise RuntimeError("MetaTrader5 package is unavailable (Linux/non-MT5 environment).")
    if tf_name not in TIMEFRAME_DELTAS:
        raise ValueError(f"Unsupported timeframe: {tf_name}")

    tf_code = _get_mt5_timeframe_code(tf_name)
    tf_delta = TIMEFRAME_DELTAS[tf_name]
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Failed to select symbol {symbol}: {mt5.last_error()}")

    rates = mt5.copy_rates_from_pos(symbol, tf_code, 0, count)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No rates returned for {symbol} {tf_name}: {mt5.last_error()}")

    df = pd.DataFrame(rates)
    df = normalize_time_column(df, "time")

    if drop_unclosed and not df.empty:
        now_utc = pd.Timestamp(datetime.now(timezone.utc)).as_unit("ns")
        last_open = df["time"].iloc[-1]
        if now_utc < last_open + tf_delta:
            df = df.iloc[:-1].reset_index(drop=True)

    return df


def fetch_latest_bundle(
    h1_bars: int = 600,
    h4_bars: int = 300,
    d1_bars: int = 150,
    drop_unclosed: bool = True,
    provider: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fetch latest closed market bundle from TwelveData REST API or local MetaTrader 5."""
    chosen = (provider or config.DATA_PROVIDER).strip().lower()
    if chosen == "twelvedata" or (mt5 is None and config.TWELVEDATA_API_KEY):
        from src.twelvedata_client import fetch_twelvedata_bundle

        return fetch_twelvedata_bundle(
            h1_bars=h1_bars,
            h4_bars=h4_bars,
            d1_bars=d1_bars,
            drop_unclosed=drop_unclosed,
        )

    if mt5 is None:
        raise RuntimeError(
            "MetaTrader5 is unavailable on this OS and TWELVEDATA_API_KEY is not set."
        )

    if not mt5.initialize():
        raise RuntimeError(f"mt5.initialize() failed: {mt5.last_error()}")

    try:
        xau_h1 = fetch_mt5_rates(config.PRIMARY_SYMBOL, "H1", h1_bars, drop_unclosed=drop_unclosed)
        xau_h4 = fetch_mt5_rates(config.PRIMARY_SYMBOL, "H4", h4_bars, drop_unclosed=drop_unclosed)
        xau_d1 = fetch_mt5_rates(config.PRIMARY_SYMBOL, "D1", d1_bars, drop_unclosed=drop_unclosed)
        intermarket = {
            sym: fetch_mt5_rates(sym, "H1", h1_bars, drop_unclosed=drop_unclosed)
            for sym in config.INTERMARKET_SYMBOLS
        }
        return xau_h1, xau_h4, xau_d1, intermarket
    finally:
        mt5.shutdown()


def download_all_data(output_dir: Path = config.DATA_RAW_DIR) -> dict[str, Path]:
    """Download primary and intermarket historical bars from MT5 and save as Parquet."""
    if mt5 is None:
        raise RuntimeError("download_all_data requires Windows MetaTrader5 terminal.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not mt5.initialize():
        raise RuntimeError(f"mt5.initialize() failed: {mt5.last_error()}")

    saved: dict[str, Path] = {}
    try:
        targets: list[tuple[str, str, int]] = [
            (config.PRIMARY_SYMBOL, tf, cnt)
            for tf, cnt in config.PRIMARY_TIMEFRAMES.items()
        ]
        for sym in config.INTERMARKET_SYMBOLS:
            targets.append((sym, "H1", config.INTERMARKET_H1_BARS))

        for sym, tf, cnt in targets:
            df = fetch_mt5_rates(sym, tf, cnt, drop_unclosed=True)
            key = f"{sym}_{tf}"
            out_path = output_dir / f"{key}.parquet"
            df.to_parquet(out_path, index=False)
            saved[key] = out_path
            start_s = df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC")
            end_s = df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC")
            print(f"Saved {key:<14}: {len(df):>6} bars | {start_s} -> {end_s} | {out_path}")
    finally:
        mt5.shutdown()

    return saved


def load_raw_data(data_dir: Path = config.DATA_RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load saved Parquet datasets and ensure UTC nanosecond timestamps."""
    datasets: dict[str, pd.DataFrame] = {}
    keys = [f"{config.PRIMARY_SYMBOL}_{tf}" for tf in config.PRIMARY_TIMEFRAMES] + [
        f"{sym}_H1" for sym in config.INTERMARKET_SYMBOLS
    ]
    for key in keys:
        path = data_dir / f"{key}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing dataset {path}. Run scripts/download_data.py first."
            )
        df = pd.read_parquet(path)
        datasets[key] = normalize_time_column(df, "time")
    return datasets
