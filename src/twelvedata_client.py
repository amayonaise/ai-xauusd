"""Cross-platform TwelveData REST API client with smart per-hour disk caching."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config

TWELVEDATA_BASE_URL = "https://api.twelvedata.com/time_series"

SYMBOL_MAP: dict[str, str] = {
    "XAUUSD": "XAU/USD",
    "XAGUSD": "SLV",
    "EURUSD": "EUR/USD",
    "USDJPY": "USD/JPY",
    "US500": "SPY",
}

INTERVAL_MAP: dict[str, tuple[str, pd.Timedelta]] = {
    "H1": ("1h", pd.Timedelta(hours=1)),
    "H4": ("4h", pd.Timedelta(hours=4)),
    "D1": ("1day", pd.Timedelta(days=1)),
}

FX_METAL_SYMBOLS = frozenset({"XAUUSD", "EURUSD", "USDJPY"})


def _forming_bar_path(cache_dir: Path = config.TWELVEDATA_CACHE_DIR) -> Path:
    return cache_dir / "XAUUSD_H1.forming.json"


def load_forming_bar(cache_dir: Path = config.TWELVEDATA_CACHE_DIR) -> dict[str, Any] | None:
    """Return the persisted forming H1 XAUUSD bar if it belongs to the current UTC hour."""
    path = _forming_bar_path(cache_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cur_hour_ts = (int(datetime.now(timezone.utc).timestamp()) // 3600) * 3600
        if int(data.get("time", -1)) != cur_hour_ts:
            return None
        return {
            "time": int(data["time"]),
            "open": float(data["open"]),
            "high": float(data["high"]),
            "low": float(data["low"]),
            "close": float(data["close"]),
        }
    except Exception:
        return None


def _parse_twelvedata_values(
    values: list[dict[str, Any]],
    symbol: str,
    tf_name: str,
    drop_unclosed: bool = True,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Parse TwelveData JSON `values` into standard OHLCV DataFrame matching MT5 schema."""
    if not values:
        raise ValueError(f"Empty values returned by TwelveData for {symbol} {tf_name}")

    _, tf_delta = INTERVAL_MAP[tf_name]
    raw = pd.DataFrame(values)
    raw["time"] = pd.to_datetime(raw["datetime"], utc=True).astype("datetime64[ns, UTC]")
    for col in ("open", "high", "low", "close"):
        raw[col] = raw[col].astype(float)

    raw = raw.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)

    # Filter out synthetic OTC weekend flat bars on FX/metals so ATR/EMA match real market sessions.
    if symbol in FX_METAL_SYMBOLS:
        dow = raw["time"].dt.day_of_week
        hour = raw["time"].dt.hour
        if tf_name == "H1":
            closed_mask = (dow == 5) | ((dow == 6) & (hour < 22)) | ((dow == 4) & (hour >= 22))
        elif tf_name == "H4":
            closed_mask = (dow == 5) | ((dow == 6) & (hour < 20))
        else:
            closed_mask = dow >= 5
        raw = raw.loc[~closed_mask].reset_index(drop=True)

    if drop_unclosed and not raw.empty:
        now_utc = pd.Timestamp(datetime.now(timezone.utc)).as_unit("ns")
        if now_utc < raw["time"].iloc[-1] + tf_delta:
            if cache_dir is not None and symbol == "XAUUSD" and tf_name == "H1":
                last_row = raw.iloc[-1]
                forming_payload = {
                    "time": int(last_row["time"].timestamp()),
                    "open": float(last_row["open"]),
                    "high": float(last_row["high"]),
                    "low": float(last_row["low"]),
                    "close": float(last_row["close"]),
                }
                cache_dir.mkdir(parents=True, exist_ok=True)
                _forming_bar_path(cache_dir).write_text(
                    json.dumps(forming_payload), encoding="utf-8"
                )
            raw = raw.iloc[:-1].reset_index(drop=True)

    if "volume" in raw.columns:
        vol_num = pd.to_numeric(raw["volume"], errors="coerce").fillna(0.0)
    else:
        vol_num = pd.Series(0.0, index=raw.index, dtype=float)

    # FX/Precious-metal spot feeds often omit volume; synthesize strictly causal range proxy.
    if (vol_num <= 0.0).all():
        tick_vol = np.maximum(
            1.0,
            ((raw["high"] - raw["low"]) / (raw["close"] + 1e-12)) * 1_000_000.0,
        )
    else:
        tick_vol = np.maximum(1.0, vol_num.to_numpy(dtype=float))

    return pd.DataFrame(
        {
            "time": raw["time"],
            "open": raw["open"],
            "high": raw["high"],
            "low": raw["low"],
            "close": raw["close"],
            "tick_volume": tick_vol.astype(float),
            "spread": np.full(len(raw), config.TWELVEDATA_DEFAULT_SPREAD_PTS, dtype=int),
            "real_volume": np.zeros(len(raw), dtype=int),
        }
    )


def _is_cache_fresh(meta_path: Path, parquet_path: Path, tf_name: str, now_utc: datetime) -> bool:
    if not meta_path.exists() or not parquet_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        age_sec = now_utc.timestamp() - float(meta.get("fetched_ts", 0.0))
        if tf_name == "D1":
            return age_sec < 6 * 3600.0
        cur_hour_key = now_utc.strftime("%Y-%m-%d-%H")
        return meta.get("fetched_hour_utc") == cur_hour_key or age_sec < 300.0
    except Exception:
        return False


def fetch_twelvedata_rates(
    symbol: str,
    tf_name: str,
    count: int,
    drop_unclosed: bool = True,
    api_key: str | None = None,
    cache_dir: Path = config.TWELVEDATA_CACHE_DIR,
) -> pd.DataFrame:
    """Fetch OHLCV bars from TwelveData with per-hour disk caching and stale-cache fallback."""
    if symbol not in SYMBOL_MAP:
        raise ValueError(f"Unsupported symbol for TwelveData: {symbol}")
    if tf_name not in INTERVAL_MAP:
        raise ValueError(f"Unsupported timeframe for TwelveData: {tf_name}")

    key = (api_key or config.TWELVEDATA_API_KEY).strip()
    if not key:
        raise RuntimeError("TWELVEDATA_API_KEY is not configured.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / f"{symbol}_{tf_name}.parquet"
    meta_path = cache_dir / f"{symbol}_{tf_name}.meta.json"
    now_utc = datetime.now(timezone.utc)

    if _is_cache_fresh(meta_path, parquet_path, tf_name, now_utc):
        cached = pd.read_parquet(parquet_path)
        cached["time"] = pd.to_datetime(cached["time"], utc=True).astype("datetime64[ns, UTC]")
        return cached.tail(count).reset_index(drop=True)

    td_symbol = SYMBOL_MAP[symbol]
    td_interval, _ = INTERVAL_MAP[tf_name]
    request_size = min(5000, max(count, int(count * 1.45))) if symbol in FX_METAL_SYMBOLS else count

    params = urllib.parse.urlencode(
        {
            "symbol": td_symbol,
            "interval": td_interval,
            "outputsize": request_size,
            "timezone": "UTC",
            "apikey": key,
        }
    )
    url = f"{TWELVEDATA_BASE_URL}?{params}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if payload.get("status") != "ok" or "values" not in payload:
            msg = payload.get("message") or str(payload)
            raise RuntimeError(f"TwelveData API error for {td_symbol} {td_interval}: {msg}")

        df = _parse_twelvedata_values(
            payload["values"],
            symbol=symbol,
            tf_name=tf_name,
            drop_unclosed=drop_unclosed,
            cache_dir=cache_dir,
        )
        if df.empty:
            raise RuntimeError(f"No valid bars parsed for {symbol} {tf_name}")

        df.to_parquet(parquet_path, index=False)
        meta_path.write_text(
            json.dumps(
                {
                    "symbol": symbol,
                    "td_symbol": td_symbol,
                    "tf_name": tf_name,
                    "fetched_ts": now_utc.timestamp(),
                    "fetched_hour_utc": now_utc.strftime("%Y-%m-%d-%H"),
                    "bars": len(df),
                }
            ),
            encoding="utf-8",
        )
        return df.tail(count).reset_index(drop=True)
    except Exception:
        if parquet_path.exists():
            cached = pd.read_parquet(parquet_path)
            cached["time"] = pd.to_datetime(cached["time"], utc=True).astype("datetime64[ns, UTC]")
            return cached.tail(count).reset_index(drop=True)
        raise


def fetch_twelvedata_bundle(
    h1_bars: int = 600,
    h4_bars: int = 300,
    d1_bars: int = 150,
    drop_unclosed: bool = True,
    api_key: str | None = None,
    cache_dir: Path = config.TWELVEDATA_CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fetch complete primary + intermarket bundle via TwelveData (7 credits on cold cache)."""
    xau_h1 = fetch_twelvedata_rates("XAUUSD", "H1", h1_bars, drop_unclosed, api_key, cache_dir)
    time.sleep(0.15)
    xau_h4 = fetch_twelvedata_rates("XAUUSD", "H4", h4_bars, drop_unclosed, api_key, cache_dir)
    time.sleep(0.15)
    xau_d1 = fetch_twelvedata_rates("XAUUSD", "D1", d1_bars, drop_unclosed, api_key, cache_dir)

    intermarket: dict[str, pd.DataFrame] = {}
    for sym in config.INTERMARKET_SYMBOLS:
        time.sleep(0.15)
        intermarket[sym] = fetch_twelvedata_rates(
            sym, "H1", h1_bars, drop_unclosed, api_key, cache_dir
        )
    return xau_h1, xau_h4, xau_d1, intermarket
