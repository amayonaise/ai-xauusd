"""Strictly causal walk-forward M15 research tailored for a $100 Standard Account (0.01 lot = 1 oz)."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.backtester import run_backtest
from src.data_loader import fetch_mt5_rates, load_raw_data, normalize_time_column
from src.features import (
    _adx,
    _atr,
    _ema,
    _macd_hist,
    _prepare_intermarket_features,
    _prepare_mtf_features,
    _rsi,
    _stoch_k,
    get_feature_columns,
)
from src.labeling import create_meta_labels
from src.model import _deduplicate_candidate_positions, _make_phase3_lgbm_classifier

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # type: ignore[assignment]

M15_PARQUET_PATH = config.DATA_RAW_DIR / "XAUUSD_M15.parquet"
M15_REPORT_PATH = config.MODELS_DIR / "m15_standard_research_report.json"
M15_BEST_TRADES_PATH = config.MODELS_DIR / "m15_best_oos_trades.csv"

M15_INITIAL_TRAIN_DAYS = 540
M15_TEST_FOLD_DAYS = 180
M15_TRAIN_CANDIDATE_STEP = 8
M15_THR_GRID = [0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56]

STD_MIN_SPREAD_USD = 0.25
STD_SLIPPAGE_PER_SIDE = 0.10


def load_or_download_m15(path: Path = M15_PARQUET_PATH) -> pd.DataFrame:
    """Load cached XAUUSD M15 parquet or download up to 99,999 closed bars from local MT5."""
    if path.exists():
        df = pd.read_parquet(path)
        return normalize_time_column(df, "time")

    if mt5 is None:
        raise RuntimeError("MetaTrader5 is required to download XAUUSD_M15.parquet.")
    if not mt5.initialize():
        raise RuntimeError(f"mt5.initialize() failed: {mt5.last_error()}")
    try:
        df = fetch_mt5_rates(config.PRIMARY_SYMBOL, "M15", 99_999, drop_unclosed=True)
    finally:
        mt5.shutdown()

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(
        f"Downloaded XAUUSD_M15: {len(df)} bars | "
        f"{df['time'].iloc[0]} -> {df['time'].iloc[-1]} -> {path}"
    )
    return df


def _prepare_causal_h1_intermarket(
    xau_h1: pd.DataFrame,
    intermarket_h1: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute H1 intermarket returns, Gold/Silver z-score, and 48h correlations stamped at H1 close_time."""
    xh1 = normalize_time_column(xau_h1, "time")
    close_xau = xh1["close"].astype(float)
    base = pd.DataFrame(
        {
            "time": xh1["time"],
            "close_time": (xh1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]"),
            "xau_close": close_xau,
            "xau_ret_1": np.log(close_xau / close_xau.shift(1)),
        }
    )

    for sym in config.INTERMARKET_SYMBOLS:
        if sym not in intermarket_h1:
            raise KeyError(f"Missing intermarket dataset for {sym}")
        prefix = sym.lower()
        im_feat = _prepare_intermarket_features(intermarket_h1[sym], prefix=prefix)
        base = pd.merge_asof(
            base.sort_values("time"),
            im_feat,
            on="time",
            direction="backward",
            tolerance=pd.Timedelta(hours=72),
        )
        cols = [f"{prefix}_ret_1", f"{prefix}_ret_6", f"{prefix}_ret_24", f"{prefix}_close_tmp"]
        base[cols] = base[cols].ffill(limit=6)

    base["usd_proxy_ret_6"] = (-base["eurusd_ret_6"] + base["usdjpy_ret_6"]) / 2.0
    base["usd_proxy_ret_24"] = (-base["eurusd_ret_24"] + base["usdjpy_ret_24"]) / 2.0

    xau_xag_log = np.log(base["xau_close"] / (base["xagusd_close_tmp"] + 1e-12))
    base["xau_xag_zscore_48"] = (
        xau_xag_log - xau_xag_log.rolling(48, min_periods=48).mean()
    ) / (xau_xag_log.rolling(48, min_periods=48).std() + 1e-9)

    base["corr_xau_eurusd_48"] = base["xau_ret_1"].rolling(48, min_periods=36).corr(
        base["eurusd_ret_1"]
    )
    base["corr_xau_usdjpy_48"] = base["xau_ret_1"].rolling(48, min_periods=36).corr(
        base["usdjpy_ret_1"]
    )
    base["corr_xau_us500_48"] = base["xau_ret_1"].rolling(48, min_periods=36).corr(
        base["us500_ret_1"]
    )

    keep_cols = [
        "close_time",
        "usd_proxy_ret_6",
        "usd_proxy_ret_24",
        "xagusd_ret_6",
        "xagusd_ret_24",
        "us500_ret_6",
        "xau_xag_zscore_48",
        "corr_xau_eurusd_48",
        "corr_xau_usdjpy_48",
        "corr_xau_us500_48",
    ]
    return base[keep_cols].sort_values("close_time").reset_index(drop=True)


def build_m15_features(
    xau_m15: pd.DataFrame,
    xau_h1: pd.DataFrame,
    xau_h4: pd.DataFrame,
    xau_d1: pd.DataFrame,
    intermarket_h1: dict[str, pd.DataFrame],
    drop_na: bool = True,
) -> pd.DataFrame:
    """Build strictly causal stationary features aligned to XAUUSD M15 bars."""
    m15 = normalize_time_column(xau_m15, "time")
    close = m15["close"].astype(float)
    open_ = m15["open"].astype(float)
    high = m15["high"].astype(float)
    low = m15["low"].astype(float)
    tick_vol = m15["tick_volume"].astype(float)

    atr_14 = _atr(m15, period=config.ATR_PERIOD)
    ret_1 = np.log(close / close.shift(1))

    feat = pd.DataFrame(
        {
            "time": m15["time"],
            "close_time": (m15["time"] + pd.Timedelta(minutes=15)).astype("datetime64[ns, UTC]"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": tick_vol,
            "spread": m15["spread"].astype(float),
            "atr_14": atr_14,
        }
    )

    # 1. M15 returns & momentum
    feat["ret_1"] = ret_1
    feat["ret_4"] = np.log(close / close.shift(4))
    feat["ret_12"] = np.log(close / close.shift(12))
    feat["ret_24"] = np.log(close / close.shift(24))
    feat["ret_48"] = np.log(close / close.shift(48))
    feat["ret_96"] = np.log(close / close.shift(96))
    feat["rsi_14"] = _rsi(close, 14)
    feat["macd_hist_norm"] = _macd_hist(close) / (atr_14 + 1e-12)
    feat["stoch_k_14"] = _stoch_k(m15, 14)

    # 2. Volatility & candle microstructure
    bar_range = high - low + 1e-12
    vol_16 = ret_1.rolling(16, min_periods=16).std()
    vol_24 = ret_1.rolling(24, min_periods=24).std()
    vol_96 = ret_1.rolling(96, min_periods=96).std()
    body_top = np.maximum(open_, close)
    body_bot = np.minimum(open_, close)

    feat["atr_pct"] = atr_14 / (close + 1e-12)
    feat["vol_24"] = vol_24
    feat["vol_ratio"] = vol_16 / (vol_96 + 1e-9)
    feat["body_ratio"] = (close - open_) / bar_range
    feat["upper_wick_ratio"] = (high - body_top) / bar_range
    feat["lower_wick_ratio"] = (body_bot - low) / bar_range
    feat["close_pos_in_bar"] = (close - low) / bar_range
    feat["rel_tick_vol"] = tick_vol / (tick_vol.rolling(96, min_periods=48).mean() + 1e-9)

    # 3. M15 trend, structure & efficiency
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    ema200 = _ema(close, 200)
    high_24 = high.rolling(24, min_periods=24).max()
    low_24 = low.rolling(24, min_periods=24).min()
    high_96 = high.rolling(96, min_periods=96).max()
    low_96 = low.rolling(96, min_periods=96).min()

    feat["close_vs_ema20_atr"] = (close - ema20) / (atr_14 + 1e-12)
    feat["close_vs_ema50_atr"] = (close - ema50) / (atr_14 + 1e-12)
    feat["close_vs_ema200_atr"] = (close - ema200) / (atr_14 + 1e-12)
    feat["ema20_vs_ema50_atr"] = (ema20 - ema50) / (atr_14 + 1e-12)
    feat["dist_high24_atr"] = (high_24 - close) / (atr_14 + 1e-12)
    feat["dist_low24_atr"] = (close - low_24) / (atr_14 + 1e-12)
    feat["dist_high96_atr"] = (high_96 - close) / (atr_14 + 1e-12)
    feat["dist_low96_atr"] = (close - low_96) / (atr_14 + 1e-12)
    feat["adx_14"] = _adx(m15, 14)

    abs_diff = close.diff().abs()
    feat["efficiency_ratio_24"] = (close - close.shift(24)).abs() / (
        abs_diff.rolling(24, min_periods=24).sum() + 1e-12
    )
    feat["efficiency_ratio_96"] = (close - close.shift(96)).abs() / (
        abs_diff.rolling(96, min_periods=96).sum() + 1e-12
    )
    atr_mean_100 = atr_14.rolling(100, min_periods=50).mean()
    atr_std_100 = atr_14.rolling(100, min_periods=50).std()
    feat["atr_zscore_100"] = (atr_14 - atr_mean_100) / (atr_std_100 + 1e-12)

    trend_sign = np.sign(feat["ema20_vs_ema50_atr"].to_numpy(dtype=float))
    trend_age = np.zeros(len(m15), dtype=float)
    run = 0
    prev = np.nan
    for idx, s in enumerate(trend_sign):
        if not np.isfinite(s) or s == 0.0:
            run = 0
            prev = np.nan
        elif s == prev:
            run += 1
        else:
            run = 1
            prev = s
        trend_age[idx] = min(run, 200) / 50.0
    feat["trend_age_m15"] = pd.Series(trend_age, index=feat.index, dtype=float)

    # 4. Strictly causal HTF (H1, H4, D1) + H1 Intermarket merged by close_time <= m15 close_time
    h1_feat = _prepare_mtf_features(xau_h1, "h1", bar_hours=1, ret_lag=6, include_adx=True)
    h4_feat = _prepare_mtf_features(xau_h4, "h4", bar_hours=4, ret_lag=3, include_adx=True)
    d1_feat = _prepare_mtf_features(xau_d1, "d1", bar_hours=24, ret_lag=5, include_adx=False)
    im_h1_feat = _prepare_causal_h1_intermarket(xau_h1, intermarket_h1)

    feat_sorted = feat.sort_values("close_time")
    for ctx_df in (h1_feat, h4_feat, d1_feat, im_h1_feat):
        feat_sorted = pd.merge_asof(
            feat_sorted,
            ctx_df,
            on="close_time",
            direction="backward",
        )
    feat = feat_sorted.sort_values("time").reset_index(drop=True)

    # 5. Session & cyclical time features (UTC)
    hour_frac = feat["time"].dt.hour + feat["time"].dt.minute / 60.0
    hour = feat["time"].dt.hour
    dow = feat["time"].dt.day_of_week
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    feat["is_london"] = ((hour >= 7) & (hour <= 15)).astype(float)
    feat["is_ny"] = ((hour >= 12) & (hour <= 20)).astype(float)
    feat["is_overlap"] = ((hour >= 12) & (hour <= 15)).astype(float)

    feat = feat.drop(columns=["close_time"])
    if drop_na:
        feature_cols = get_feature_columns(feat)
        feat = feat.dropna(subset=feature_cols + ["atr_14"]).reset_index(drop=True)
    return feat


def run_m15_causality_check(
    xau_m15: pd.DataFrame,
    xau_h1: pd.DataFrame,
    xau_h4: pd.DataFrame,
    xau_d1: pd.DataFrame,
    intermarket_h1: dict[str, pd.DataFrame],
) -> None:
    """Assert zero future-data leakage when tail M15 and H1 bars are mutated."""
    m15_slice = xau_m15.iloc[-2000:].copy().reset_index(drop=True)
    cutoff_m15_time = m15_slice["time"].iloc[-201]
    h1_slice = xau_h1[xau_h1["time"] <= m15_slice["time"].iloc[-1] + pd.Timedelta(hours=2)].copy().reset_index(drop=True)

    base = build_m15_features(m15_slice, h1_slice, xau_h4, xau_d1, intermarket_h1, drop_na=False)

    m15_mut = m15_slice.copy()
    m15_mut.loc[m15_mut.index >= len(m15_mut) - 200, ["open", "high", "low", "close"]] *= 1.35

    h1_mut = h1_slice.copy()
    # Mutate all H1 bars whose close_time > cutoff_m15_time + 15min (not yet closed at cutoff)
    h1_unclosed_mask = (h1_mut["time"] + pd.Timedelta(hours=1)) > (cutoff_m15_time + pd.Timedelta(minutes=15))
    h1_mut.loc[h1_unclosed_mask, ["open", "high", "low", "close"]] *= 1.35

    # Also truncate H4/D1 bars unclosed at cutoff to test strict causality across all HTF inputs
    h4_mut = xau_h4.copy()
    h4_mut.loc[(h4_mut["time"] + pd.Timedelta(hours=4)) > (cutoff_m15_time + pd.Timedelta(minutes=15)), ["open", "high", "low", "close"]] *= 1.35
    d1_mut = xau_d1.copy()
    d1_mut.loc[(d1_mut["time"] + pd.Timedelta(hours=24)) > (cutoff_m15_time + pd.Timedelta(minutes=15)), ["open", "high", "low", "close"]] *= 1.35
    im_mut = {}
    for sym, df in intermarket_h1.items():
        tmp = df.copy()
        tmp.loc[(tmp["time"] + pd.Timedelta(hours=1)) > (cutoff_m15_time + pd.Timedelta(minutes=15)), ["open", "high", "low", "close"]] *= 1.35
        im_mut[sym] = tmp

    mutated = build_m15_features(m15_mut, h1_mut, h4_mut, d1_mut, im_mut, drop_na=False)

    pre_mask = base["time"] <= cutoff_m15_time
    cols = get_feature_columns(base) + ["atr_14"]
    for col in cols:
        a = base.loc[pre_mask, col].to_numpy(dtype=float)
        b = mutated.loc[pre_mask, col].to_numpy(dtype=float)
        if not np.allclose(a, b, equal_nan=True, atol=1e-12, rtol=1e-12):
            raise AssertionError(f"Causality violation detected in column '{col}'!")
    print(f"Causality check PASSED across {len(cols)} M15/HTF/intermarket columns.")


def build_primary_and_meta(feat_df: pd.DataFrame, strategy_type: str, non_asia: bool, donchian_window_18: bool = False) -> tuple[pd.Series, pd.DataFrame, list[str]]:
    """Construct primary_side and strictly causal side-aligned meta-features for a variant."""
    entry_ts = feat_df["time"] + pd.Timedelta(minutes=15)
    entry_hour = entry_ts.dt.hour
    entry_min = entry_ts.dt.minute

    extra_cols: dict[str, pd.Series] = {}

    if strategy_type == "ema_adx":
        m15_ema = feat_df["ema20_vs_ema50_atr"].astype(float)
        h1_ema = feat_df["h1_ema_diff_atr"].astype(float)
        h4_ema = feat_df["h4_ema_diff_atr"].astype(float)
        adx = feat_df["adx_14"].astype(float)
        buy = (m15_ema > 0.0) & (h1_ema > 0.0) & (h4_ema > 0.0) & (adx > 20.0)
        sell = (m15_ema < 0.0) & (h1_ema < 0.0) & (h4_ema < 0.0) & (adx > 20.0)
        primary_side = np.where(buy, 1, np.where(sell, -1, 0))
    elif strategy_type == "pullback":
        h1_ema = feat_df["h1_ema_diff_atr"].astype(float)
        h4_ema = feat_df["h4_ema_diff_atr"].astype(float)
        c_ema20 = feat_df["close_vs_ema20_atr"].astype(float)
        rsi = feat_df["rsi_14"].astype(float)
        buy = (h1_ema > 0.0) & (h4_ema > 0.0) & ((c_ema20 <= 0.0) | (rsi <= 45.0))
        sell = (h1_ema < 0.0) & (h4_ema < 0.0) & ((c_ema20 >= 0.0) | (rsi >= 55.0))
        primary_side = np.where(buy, 1, np.where(sell, -1, 0))
    elif strategy_type == "donchian24":
        prev_high_24 = feat_df["high"].shift(1).rolling(24, min_periods=24).max()
        prev_low_24 = feat_df["low"].shift(1).rolling(24, min_periods=24).min()
        close = feat_df["close"].astype(float)
        atr = feat_df["atr_14"].astype(float)
        h1_ema = feat_df["h1_ema_diff_atr"].astype(float)
        buy = (close > prev_high_24) & (h1_ema > 0.0)
        sell = (close < prev_low_24) & (h1_ema < 0.0)
        primary_side = np.where(buy, 1, np.where(sell, -1, 0))
        margin = np.where(
            primary_side == 1,
            (close - prev_high_24) / (atr + 1e-12),
            np.where(primary_side == -1, (prev_low_24 - close) / (atr + 1e-12), 0.0),
        )
        extra_cols["breakout_margin_atr"] = pd.Series(margin, index=feat_df.index, dtype=float).fillna(0.0)
        extra_cols["range24_atr"] = ((prev_high_24 - prev_low_24) / (atr + 1e-12)).fillna(0.0)
    else:
        raise ValueError(f"Unknown strategy_type: {strategy_type}")

    primary_s = pd.Series(primary_side, index=feat_df.index, dtype=int)
    if non_asia:
        if donchian_window_18:
            allowed = ((entry_hour >= 7) & (entry_hour <= 17)) | ((entry_hour == 18) & (entry_min == 0))
        else:
            allowed = (entry_hour >= 7) & (entry_hour <= 20)
        primary_s = primary_s.where(allowed, 0)

    side = primary_s.astype(float)
    meta = pd.DataFrame(
        {
            "side": side,
            "aligned_d1_trend": side * feat_df["d1_ema_diff_atr"],
            "aligned_d1_close_ema50": side * feat_df["d1_close_vs_ema50_atr"],
            "aligned_d1_ret_5": side * feat_df["d1_ret_5"],
            "aligned_h4_trend": side * feat_df["h4_ema_diff_atr"],
            "aligned_h4_close_ema50": side * feat_df["h4_close_vs_ema50_atr"],
            "aligned_h4_ret_3": side * feat_df["h4_ret_3"],
            "aligned_h1_trend": side * feat_df["h1_ema_diff_atr"],
            "aligned_h1_close_ema50": side * feat_df["h1_close_vs_ema50_atr"],
            "aligned_h1_ret_6": side * feat_df["h1_ret_6"],
            "aligned_m15_trend": side * feat_df["ema20_vs_ema50_atr"],
            "aligned_m15_close_ema20": side * feat_df["close_vs_ema20_atr"],
            "aligned_m15_close_ema50": side * feat_df["close_vs_ema50_atr"],
            "aligned_m15_close_ema200": side * feat_df["close_vs_ema200_atr"],
            "aligned_m15_ret_4": side * feat_df["ret_4"],
            "aligned_m15_ret_24": side * feat_df["ret_24"],
            "aligned_m15_ret_96": side * feat_df["ret_96"],
            "aligned_rsi_14": side * (feat_df["rsi_14"] - 50.0),
            "aligned_stoch_k_14": side * (feat_df["stoch_k_14"] - 50.0),
            "aligned_macd_hist": side * feat_df["macd_hist_norm"],
            "aligned_body_ratio": side * feat_df["body_ratio"],
            "aligned_close_pos": side * (feat_df["close_pos_in_bar"] - 0.5),
            "aligned_usd_proxy_6": -side * feat_df["usd_proxy_ret_6"],
            "aligned_usd_proxy_24": -side * feat_df["usd_proxy_ret_24"],
            "aligned_xag_ret_6": side * feat_df["xagusd_ret_6"],
            "aligned_xag_ret_24": side * feat_df["xagusd_ret_24"],
            "aligned_us500_ret_6": side * feat_df["us500_ret_6"],
            "efficiency_ratio_24": feat_df["efficiency_ratio_24"],
            "efficiency_ratio_96": feat_df["efficiency_ratio_96"],
            "atr_zscore_100": feat_df["atr_zscore_100"],
            "trend_age_m15": feat_df["trend_age_m15"],
            "atr_pct": feat_df["atr_pct"],
            "vol_ratio": feat_df["vol_ratio"],
            "adx_14": feat_df["adx_14"],
            "h1_adx_14": feat_df["h1_adx_14"],
            "h4_adx_14": feat_df["h4_adx_14"],
            "rel_tick_vol": feat_df["rel_tick_vol"],
            "hour_sin": feat_df["hour_sin"],
            "hour_cos": feat_df["hour_cos"],
            "is_london": feat_df["is_london"],
            "is_ny": feat_df["is_ny"],
            "is_overlap": feat_df["is_overlap"],
            "xau_xag_zscore_48": feat_df["xau_xag_zscore_48"],
            "corr_xau_eurusd_48": feat_df["corr_xau_eurusd_48"],
            "corr_xau_usdjpy_48": feat_df["corr_xau_usdjpy_48"],
            "corr_xau_us500_48": feat_df["corr_xau_us500_48"],
        },
        index=feat_df.index,
    )
    for k, s in extra_cols.items():
        meta[k] = s
    return primary_s, meta, list(meta.columns)


def simulate_100_standard(
    trades_df: pd.DataFrame,
    start_year: int | None = None,
    start_eq: float = 100.0,
    lev: float = 500.0,
    stop_out_pct: float = 0.20,
    max_sl_pct: float | None = None,
) -> dict[str, Any]:
    """Simulate a real $100 Standard Account (fixed min 0.01 lot = 1 oz, Lev 1:500, 20% Stop-Out)."""
    if trades_df.empty:
        return {
            "start_year": start_year or "ALL",
            "trades": 0,
            "skipped_sl": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "final_equity": start_eq,
            "min_equity": start_eq,
            "max_dd_pct": 0.0,
            "max_loss_streak": 0,
            "mc": False,
        }

    sub = trades_df.copy()
    sub["entry_time"] = pd.to_datetime(sub["entry_time"], utc=True)
    if start_year is not None:
        sub = sub[sub["entry_time"].dt.year >= start_year]

    eq = float(start_eq)
    peak = float(start_eq)
    min_eq = float(start_eq)
    max_dd = 0.0
    trades = 0
    skipped = 0
    wins = 0
    gw = 0.0
    gl = 0.0
    ls = 0
    max_ls = 0
    mc = False

    for _, r in sub.iterrows():
        units = float(r["units_oz"])
        if units <= 0:
            continue
        pnl_1oz = float(r["pnl_usd"]) / units
        sl_1oz = float(r["sl_usd_1oz"])

        if max_sl_pct is not None and sl_1oz > eq * max_sl_pct:
            skipped += 1
            continue

        margin = float(r["entry_price"]) / lev
        if eq < margin * 1.05:
            mc = True
            break

        eq += pnl_1oz
        trades += 1
        if eq <= margin * stop_out_pct:
            eq = max(0.0, eq)
            min_eq = min(min_eq, eq)
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)
            mc = True
            break

        if pnl_1oz > 0:
            wins += 1
            gw += pnl_1oz
            ls = 0
        else:
            gl += abs(pnl_1oz)
            ls += 1
            max_ls = max(max_ls, ls)

        peak = max(peak, eq)
        min_eq = min(min_eq, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0)

    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
    return {
        "start_year": start_year or "ALL",
        "trades": int(trades),
        "skipped_sl": int(skipped),
        "win_rate": round(wins / trades, 4) if trades else 0.0,
        "profit_factor": round(pf, 3),
        "final_equity": round(eq, 2),
        "min_equity": round(min_eq, 2),
        "max_dd_pct": round(max_dd, 2),
        "max_loss_streak": int(max_ls),
        "mc": bool(mc),
    }


def eval_m15_variant(
    spec: dict[str, Any],
    feat_df: pd.DataFrame,
) -> tuple[dict[str, Any], dict[float, Any], pd.DataFrame, np.ndarray]:
    """Run expanding walk-forward R-weighted LightGBM on one M15 strategy variant."""
    t0 = time.perf_counter()
    name = spec["name"]
    sl_mult = float(spec["sl_mult"])
    tp_mult = float(spec["tp_mult"])
    horizon = int(spec["horizon"])
    be_trigger_atr = spec["be_trigger_atr"]
    embargo_bars = horizon + 4

    primary_s, meta_X, meta_cols = build_primary_and_meta(
        feat_df,
        strategy_type=spec["strategy_type"],
        non_asia=bool(spec["non_asia"]),
        donchian_window_18=bool(spec.get("donchian_window_18", False)),
    )

    valid_mask = meta_X[meta_cols].notna().all(axis=1)
    df_v = feat_df.loc[valid_mask].reset_index(drop=True)
    prim_v = primary_s.loc[valid_mask].reset_index(drop=True)
    meta_X_v = meta_X.loc[valid_mask, meta_cols].reset_index(drop=True)

    meta_labels_df = create_meta_labels(
        df_v,
        prim_v,
        horizon=horizon,
        tp_mult=tp_mult,
        sl_mult=sl_mult,
        min_spread_usd=STD_MIN_SPREAD_USD,
        slippage_per_side=STD_SLIPPAGE_PER_SIDE,
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
        be_trigger_atr=be_trigger_atr,
    )

    cand_mask = (prim_v != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X_v.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()
    r_cand = meta_labels_df["meta_r_mult"].iloc[cand_bar_indices].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(df_v)
    times = df_v["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - horizon - 1]
    fold_start_time = start_time + pd.Timedelta(days=M15_INITIAL_TRAIN_DAYS)

    oos_bars_list: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)

    folds = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=M15_TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(
            ((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy()
        )
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])

        elig_pos = np.flatnonzero(cand_bar_indices < (test_first_bar_idx - embargo_bars))
        spaced_rel = _deduplicate_candidate_positions(
            cand_bar_indices[elig_pos], min_step=M15_TRAIN_CANDIDATE_STEP
        )
        spaced_pos = elig_pos[spaced_rel]
        if len(spaced_pos) < 160:
            spaced_pos = elig_pos

        n_spaced = len(spaced_pos)
        val_count = max(80, int(n_spaced * config.VAL_FRACTION))
        if n_spaced - val_count < 80:
            val_count = max(40, n_spaced // 5)
        val_pos = spaced_pos[-val_count:]
        inner_val_first = int(cand_bar_indices[val_pos[0]])
        tr_pos = spaced_pos[cand_bar_indices[spaced_pos] < (inner_val_first - embargo_bars)]
        if len(tr_pos) < 80:
            raise ValueError(f"[{name}] Insufficient train samples ({len(tr_pos)}) at fold {folds}")

        clf = _make_phase3_lgbm_classifier()
        clf.fit(
            X_cand.iloc[tr_pos],
            y_cand[tr_pos],
            sample_weight=weights[tr_pos],
            eval_X=X_cand.iloc[val_pos],
            eval_y=y_cand[val_pos],
            eval_sample_weight=[weights[val_pos]],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        cand_pos = np.flatnonzero(
            (cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx)
        )
        if len(cand_pos) > 0:
            p_win = np.clip(clf.predict_proba(X_cand.iloc[cand_pos])[:, 1], 1e-6, 1.0 - 1e-6)
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)

        oos_bars_list.append(fold_bars)
        folds += 1
        cur_start = cur_end

    cat_bars = np.concatenate(oos_bars_list)
    oos_df = df_v.iloc[cat_bars].reset_index(drop=True)
    oos_sides = prim_v.iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)
    spaced_oos_rel = _deduplicate_candidate_positions(cat_cand_bars, min_step=M15_TRAIN_CANDIDATE_STEP)

    roc_all = float(roc_auc_score(cat_cand_y, cat_cand_probs))
    roc_spaced = float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))

    # Unfiltered primary baseline probs (all candidates taken at thr=0.50)
    raw_probs = np.zeros((len(oos_df), 3), dtype=float)
    raw_probs[oos_sides == 1, 1] = 1.0
    raw_probs[oos_sides == -1, 2] = 1.0
    raw_probs[oos_sides == 0, 0] = 1.0

    meta_probs = np.zeros((len(oos_df), 3), dtype=float)
    meta_probs[oos_sides == 1, 1] = oos_p_win[oos_sides == 1]
    meta_probs[oos_sides == -1, 2] = oos_p_win[oos_sides == -1]
    meta_probs[oos_sides == 0, 0] = 1.0

    bt_kwargs = {
        "horizon": horizon,
        "tp_mult": tp_mult,
        "sl_mult": sl_mult,
        "min_spread_usd": STD_MIN_SPREAD_USD,
        "slippage_per_side": STD_SLIPPAGE_PER_SIDE,
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
        "be_trigger_atr": be_trigger_atr,
    }

    bt_unfiltered = run_backtest(oos_df, raw_probs, threshold=0.50, prob_sizing=False, **bt_kwargs)

    scaled_sweep: list[dict[str, Any]] = []
    bt_scaled_by_thr: dict[float, Any] = {}
    for thr in M15_THR_GRID:
        bt_s = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        if not bt_s.trades_df.empty:
            bt_s.trades_df["sl_usd_1oz"] = sl_mult * bt_s.trades_df["atr_14"].astype(float)
        scaled_sweep.append(bt_s.summary)
        bt_scaled_by_thr[thr] = bt_s

    eligible = [s for s in scaled_sweep if s["total_trades"] >= 150]
    best_scaled = max(
        eligible if eligible else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_scaled["threshold"])
    best_bt = bt_scaled_by_thr[best_thr]

    std100_raw = {
        str(yr): simulate_100_standard(best_bt.trades_df, start_year=yr, max_sl_pct=None)
        for yr in (2024, 2025, 2026)
    }
    std100_cap25 = {
        str(yr): simulate_100_standard(best_bt.trades_df, start_year=yr, max_sl_pct=0.25)
        for yr in (2024, 2025, 2026)
    }

    elapsed = round(time.perf_counter() - t0, 1)
    result = {
        "name": name,
        "strategy_type": spec["strategy_type"],
        "non_asia": spec["non_asia"],
        "sl_mult": sl_mult,
        "tp_mult": tp_mult,
        "horizon_bars": horizon,
        "be_trigger_atr": be_trigger_atr,
        "folds": folds,
        "oos_period": f"{oos_df['time'].iloc[0]} -> {oos_df['time'].iloc[-1]}",
        "oos_candidates": int(len(cat_cand_y)),
        "positive_rate": round(float(cat_cand_y.mean()), 4),
        "roc_auc_all": round(roc_all, 4),
        "roc_auc_spaced": round(roc_spaced, 4),
        "brier": round(brier, 4),
        "unfiltered_primary": bt_unfiltered.summary,
        "scaled_at_050": bt_scaled_by_thr[0.50].summary,
        "best_scaled": best_scaled,
        "std100_best_raw": std100_raw,
        "std100_best_cap25": std100_cap25,
        "scaled_sweep": scaled_sweep,
        "elapsed_sec": elapsed,
    }
    return result, bt_scaled_by_thr, oos_df, meta_probs


def main() -> int:
    print("Loading datasets...")
    xau_m15 = load_or_download_m15()
    datasets = load_raw_data()
    xau_h1 = datasets[f"{config.PRIMARY_SYMBOL}_H1"]
    xau_h4 = datasets[f"{config.PRIMARY_SYMBOL}_H4"]
    xau_d1 = datasets[f"{config.PRIMARY_SYMBOL}_D1"]
    intermarket_h1 = {sym: datasets[f"{sym}_H1"] for sym in config.INTERMARKET_SYMBOLS}

    max_h1_close = xau_h1["time"].max() + pd.Timedelta(hours=1)
    xau_m15 = xau_m15[(xau_m15["time"] + pd.Timedelta(minutes=15)) <= max_h1_close].reset_index(drop=True)
    print(
        f"Trimmed XAUUSD M15 to {len(xau_m15)} bars | "
        f"{xau_m15['time'].iloc[0]} -> {xau_m15['time'].iloc[-1]}"
    )

    run_m15_causality_check(xau_m15, xau_h1, xau_h4, xau_d1, intermarket_h1)
    feat_df = build_m15_features(xau_m15, xau_h1, xau_h4, xau_d1, intermarket_h1, drop_na=True)
    print(f"Built M15 feature matrix: {len(feat_df)} rows x {len(get_feature_columns(feat_df))} features")

    variants = [
        {
            "name": "m15_ema_adx_all_15_36",
            "strategy_type": "ema_adx",
            "non_asia": False,
            "sl_mult": 1.5,
            "tp_mult": 3.6,
            "horizon": 48,
            "be_trigger_atr": None,
        },
        {
            "name": "m15_ema_adx_nonasia_15_36",
            "strategy_type": "ema_adx",
            "non_asia": True,
            "sl_mult": 1.5,
            "tp_mult": 3.6,
            "horizon": 48,
            "be_trigger_atr": None,
        },
        {
            "name": "m15_ema_adx_nonasia_18_42",
            "strategy_type": "ema_adx",
            "non_asia": True,
            "sl_mult": 1.8,
            "tp_mult": 4.2,
            "horizon": 64,
            "be_trigger_atr": None,
        },
        {
            "name": "m15_ema_adx_nonasia_be18",
            "strategy_type": "ema_adx",
            "non_asia": True,
            "sl_mult": 1.5,
            "tp_mult": 3.6,
            "horizon": 48,
            "be_trigger_atr": 1.8,
        },
        {
            "name": "m15_pullback_nonasia_16_36",
            "strategy_type": "pullback",
            "non_asia": True,
            "sl_mult": 1.6,
            "tp_mult": 3.6,
            "horizon": 48,
            "be_trigger_atr": None,
        },
        {
            "name": "m15_donchian24_h1_16_36",
            "strategy_type": "donchian24",
            "non_asia": True,
            "donchian_window_18": True,
            "sl_mult": 1.6,
            "tp_mult": 3.6,
            "horizon": 48,
            "be_trigger_atr": None,
        },
    ]

    results: list[dict[str, Any]] = []
    artifacts_by_name: dict[str, tuple[dict[float, Any], dict[str, Any]]] = {}

    for spec in variants:
        print(f"\n--- Running {spec['name']} ---")
        res, bt_map, oos_df_v, meta_probs_v = eval_m15_variant(spec, feat_df)
        results.append(res)
        artifacts_by_name[spec["name"]] = (bt_map, spec, oos_df_v, meta_probs_v)
        bs = res["best_scaled"]
        uf = res["unfiltered_primary"]
        print(
            f"  Done in {res['elapsed_sec']}s | Unf PF={uf['profit_factor']:.3f} ({uf['total_trades']}tr) | "
            f"Best thr={bs['threshold']:.2f}: {bs['total_trades']}tr WR={bs['win_rate']*100:.1f}% "
            f"PF={bs['profit_factor']:.3f} Ret={bs['total_return_pct']:+.2f}% DD={bs['max_drawdown_pct']:.2f}% "
            f"Sharpe={bs['sharpe_daily']:+.3f} AUC(sp)={res['roc_auc_spaced']:.4f}"
        )

    print("\n=== M15 WALK-FORWARD BENCHMARK SUMMARY (Standard Spread >= $0.25 + $0.10/side slip) ===")
    hdr = f"{'Variant':<26} | {'Thr':>4} | {'Tr':>4} | {'WR':>6} | {'PF':>5} | {'Ret%':>8} | {'DD%':>6} | {'Sharpe':>6} | {'AUC':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        b = r["best_scaled"]
        print(
            f"{r['name']:<26} | {b['threshold']:>4.2f} | {b['total_trades']:>4} | "
            f"{b['win_rate']*100:>5.1f}% | {b['profit_factor']:>5.3f} | "
            f"{b['total_return_pct']:>+7.2f}% | {b['max_drawdown_pct']:>5.2f}% | "
            f"{b['sharpe_daily']:>+6.3f} | {r['roc_auc_spaced']:>6.4f}"
        )

    best_var = max(
        results,
        key=lambda r: (
            r["best_scaled"]["sharpe_daily"],
            r["best_scaled"]["profit_factor"],
            r["best_scaled"]["total_return_pct"],
        ),
    )
    best_name = best_var["name"]
    best_thr = float(best_var["best_scaled"]["threshold"])
    best_bt_map, best_spec, best_oos_df, best_meta_probs = artifacts_by_name[best_name]
    best_bt = best_bt_map[best_thr]

    print(f"\n=== TOP M15 VARIANT: {best_name} (thr={best_thr:.2f}) ===")
    for y in best_var["best_scaled"]["yearly_summary"]:
        print(
            f"  {y['year']}: trades={y['trades']:>4}, WR={y['win_rate']*100:>5.1f}%, "
            f"PF={y['profit_factor']:>5.2f}, net=${y['net_pnl_usd']:>9.2f}"
        )

    print("\n=== $100 STANDARD ACCOUNT SIM (Fixed 0.01 lot = 1 oz, Lev 1:500, Stop-Out 20%) ===")
    for r in results:
        b = r["best_scaled"]
        s24 = r["std100_best_raw"]["2024"]
        s26 = r["std100_best_raw"]["2026"]
        c26 = r["std100_best_cap25"]["2026"]
        print(
            f"{r['name']:<26} (thr={b['threshold']:.2f}) | "
            f"2024->${s24['final_equity']:>6.2f} (DD {s24['max_dd_pct']:>4.1f}%{' MC' if s24['mc'] else ''}) | "
            f"2026->${s26['final_equity']:>6.2f} (DD {s26['max_dd_pct']:>4.1f}%{' MC' if s26['mc'] else ''}) | "
            f"2026 Cap25->${c26['final_equity']:>6.2f} (sk {c26['skipped_sl']}, DD {c26['max_dd_pct']:>4.1f}%)"
        )

    if not best_bt.trades_df.empty:
        best_bt.trades_df.to_csv(M15_BEST_TRADES_PATH, index=False)
        print(f"\nSaved best M15 OOS trades ({len(best_bt.trades_df)} rows): {M15_BEST_TRADES_PATH}")

    stress_results = _run_spread_stress(best_spec, best_thr, best_oos_df, best_meta_probs)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "config": {
            "initial_train_days": M15_INITIAL_TRAIN_DAYS,
            "test_fold_days": M15_TEST_FOLD_DAYS,
            "train_candidate_step": M15_TRAIN_CANDIDATE_STEP,
            "std_min_spread_usd": STD_MIN_SPREAD_USD,
            "std_slippage_per_side": STD_SLIPPAGE_PER_SIDE,
            "swap_usd_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
            "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        },
        "variants": results,
        "top_variant": best_name,
        "spread_stress_test": stress_results,
    }
    M15_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved M15 research report: {M15_REPORT_PATH}")
    return 0


def _run_spread_stress(
    spec: dict[str, Any],
    thr: float,
    oos_df: pd.DataFrame,
    meta_probs: np.ndarray,
) -> list[dict[str, Any]]:
    """Run exact spread sensitivity test (min_spread = 0.25, 0.30, 0.35) on the winning M15 model."""
    sl_mult = float(spec["sl_mult"])
    tp_mult = float(spec["tp_mult"])
    horizon = int(spec["horizon"])
    be_trigger_atr = spec["be_trigger_atr"]

    print(f"\n=== STANDARD SPREAD STRESS TEST on {spec['name']} (thr={thr:.2f}) ===")
    stress_out: list[dict[str, Any]] = []
    for sp in (0.25, 0.30, 0.35):
        bt = run_backtest(
            oos_df,
            meta_probs,
            threshold=thr,
            prob_sizing=True,
            horizon=horizon,
            tp_mult=tp_mult,
            sl_mult=sl_mult,
            min_spread_usd=sp,
            slippage_per_side=STD_SLIPPAGE_PER_SIDE,
            swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
            close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
            friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
            be_trigger_atr=be_trigger_atr,
        )
        if not bt.trades_df.empty:
            bt.trades_df["sl_usd_1oz"] = sl_mult * bt.trades_df["atr_14"].astype(float)
        s100_24 = simulate_100_standard(bt.trades_df, start_year=2024)
        s100_26 = simulate_100_standard(bt.trades_df, start_year=2026)
        s = bt.summary
        row = {
            "min_spread_usd": sp,
            "summary": s,
            "std100_2024": s100_24,
            "std100_2026": s100_26,
        }
        stress_out.append(row)
        print(
            f"  Spread ${sp:.2f}: Tr={s['total_trades']:>3} | WR={s['win_rate']*100:>5.1f}% | "
            f"PF={s['profit_factor']:>5.3f} | Ret={s['total_return_pct']:>+7.2f}% | "
            f"DD={s['max_drawdown_pct']:>5.2f}% | Sharpe={s['sharpe_daily']:>+6.3f} | "
            f"$100('24)->${s100_24['final_equity']:>6.2f} | $100('26)->${s100_26['final_equity']:>6.2f}"
        )
    return stress_out


if __name__ == "__main__":
    raise SystemExit(main())
