"""Strictly causal, stationary multi-timeframe and intermarket feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.data_loader import normalize_time_column

META_COLUMNS = frozenset(
    {
        "time",
        "close_time",
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        "real_volume",
        "atr_14",
    }
)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=df.index,
    )

    atr_val = _atr(df, period=period)
    plus_di = 100.0 * (
        plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
        / (atr_val + 1e-12)
    )
    minus_di = 100.0 * (
        minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
        / (atr_val + 1e-12)
    )
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _macd_hist(close: pd.Series) -> pd.Series:
    fast = _ema(close, 12)
    slow = _ema(close, 26)
    macd = fast - slow
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    return macd - signal


def _stoch_k(df: pd.DataFrame, period: int = 14) -> pd.Series:
    low_n = df["low"].rolling(period, min_periods=period).min()
    high_n = df["high"].rolling(period, min_periods=period).max()
    return 100.0 * (df["close"] - low_n) / (high_n - low_n + 1e-12)


def _prepare_mtf_features(
    mtf_df: pd.DataFrame,
    prefix: str,
    bar_hours: int,
    ret_lag: int,
    include_adx: bool,
) -> pd.DataFrame:
    df = normalize_time_column(mtf_df, "time")
    close = df["close"]
    atr_14 = _atr(df, period=14)
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)

    out = pd.DataFrame(
        {
            "close_time": (df["time"] + pd.Timedelta(hours=bar_hours)).astype(
                "datetime64[ns, UTC]"
            ),
            f"{prefix}_ema_diff_atr": (ema20 - ema50) / (atr_14 + 1e-12),
            f"{prefix}_close_vs_ema50_atr": (close - ema50) / (atr_14 + 1e-12),
            f"{prefix}_rsi_14": _rsi(close, 14),
            f"{prefix}_ret_{ret_lag}": np.log(close / close.shift(ret_lag)),
        }
    )
    if include_adx:
        out[f"{prefix}_adx_14"] = _adx(df, 14)
    return out.sort_values("close_time").reset_index(drop=True)


def _prepare_intermarket_features(
    sym_df: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    df = normalize_time_column(sym_df, "time")
    close = df["close"]
    out = pd.DataFrame(
        {
            "time": df["time"],
            f"{prefix}_close_tmp": close,
            f"{prefix}_ret_1": np.log(close / close.shift(1)),
            f"{prefix}_ret_6": np.log(close / close.shift(6)),
            f"{prefix}_ret_24": np.log(close / close.shift(24)),
        }
    )
    return out.sort_values("time").reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered model input feature columns (excluding raw OHLCV/time/atr)."""
    return [c for c in df.columns if c not in META_COLUMNS]


def build_features(
    xau_h1: pd.DataFrame,
    xau_h4: pd.DataFrame,
    xau_d1: pd.DataFrame,
    intermarket_h1: dict[str, pd.DataFrame],
    drop_na: bool = True,
) -> pd.DataFrame:
    """Build strictly causal stationary features aligned to XAUUSD H1 bars."""
    h1 = normalize_time_column(xau_h1, "time")
    close = h1["close"].astype(float)
    open_ = h1["open"].astype(float)
    high = h1["high"].astype(float)
    low = h1["low"].astype(float)
    tick_vol = h1["tick_volume"].astype(float)

    atr_14 = _atr(h1, period=config.ATR_PERIOD)
    ret_1 = np.log(close / close.shift(1))

    feat = pd.DataFrame(
        {
            "time": h1["time"],
            "close_time": (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": tick_vol,
            "spread": h1["spread"].astype(float),
            "atr_14": atr_14,
        }
    )

    # 1. XAUUSD H1 returns & momentum
    feat["ret_1"] = ret_1
    feat["ret_3"] = np.log(close / close.shift(3))
    feat["ret_6"] = np.log(close / close.shift(6))
    feat["ret_12"] = np.log(close / close.shift(12))
    feat["ret_24"] = np.log(close / close.shift(24))
    feat["ret_48"] = np.log(close / close.shift(48))
    feat["rsi_14"] = _rsi(close, 14)
    feat["macd_hist_norm"] = _macd_hist(close) / (atr_14 + 1e-12)
    feat["stoch_k_14"] = _stoch_k(h1, 14)

    # 2. Volatility & candle microstructure
    bar_range = high - low + 1e-12
    vol_12 = ret_1.rolling(12, min_periods=12).std()
    vol_24 = ret_1.rolling(24, min_periods=24).std()
    vol_72 = ret_1.rolling(72, min_periods=72).std()
    body_top = np.maximum(open_, close)
    body_bot = np.minimum(open_, close)

    feat["atr_pct"] = atr_14 / (close + 1e-12)
    feat["vol_24"] = vol_24
    feat["vol_ratio"] = vol_12 / (vol_72 + 1e-9)
    feat["body_ratio"] = (close - open_) / bar_range
    feat["upper_wick_ratio"] = (high - body_top) / bar_range
    feat["lower_wick_ratio"] = (body_bot - low) / bar_range
    feat["close_pos_in_bar"] = (close - low) / bar_range
    feat["rel_tick_vol"] = tick_vol / (tick_vol.rolling(24, min_periods=24).mean() + 1e-9)

    # 3. Trend & structure (H1)
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    ema200 = _ema(close, 200)
    high_24 = high.rolling(24, min_periods=24).max()
    low_24 = low.rolling(24, min_periods=24).min()
    high_72 = high.rolling(72, min_periods=72).max()
    low_72 = low.rolling(72, min_periods=72).min()

    feat["close_vs_ema20_atr"] = (close - ema20) / (atr_14 + 1e-12)
    feat["close_vs_ema50_atr"] = (close - ema50) / (atr_14 + 1e-12)
    feat["close_vs_ema200_atr"] = (close - ema200) / (atr_14 + 1e-12)
    feat["ema20_vs_ema50_atr"] = (ema20 - ema50) / (atr_14 + 1e-12)
    feat["dist_high24_atr"] = (high_24 - close) / (atr_14 + 1e-12)
    feat["dist_low24_atr"] = (close - low_24) / (atr_14 + 1e-12)
    feat["dist_high72_atr"] = (high_72 - close) / (atr_14 + 1e-12)
    feat["dist_low72_atr"] = (close - low_72) / (atr_14 + 1e-12)
    feat["adx_14"] = _adx(h1, 14)

    # 4. Causal H4 & D1 context (merged strictly by close_time <= h1 close_time)
    h4_feat = _prepare_mtf_features(xau_h4, "h4", bar_hours=4, ret_lag=3, include_adx=True)
    d1_feat = _prepare_mtf_features(xau_d1, "d1", bar_hours=24, ret_lag=5, include_adx=False)

    feat = pd.merge_asof(
        feat.sort_values("close_time"),
        h4_feat,
        on="close_time",
        direction="backward",
    )
    feat = pd.merge_asof(
        feat.sort_values("close_time"),
        d1_feat,
        on="close_time",
        direction="backward",
    )
    feat = feat.sort_values("time").reset_index(drop=True)

    # 5. Time & session features (UTC)
    hour = feat["time"].dt.hour
    dow = feat["time"].dt.day_of_week
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    feat["is_asia"] = ((hour >= 0) & (hour <= 6)).astype(float)
    feat["is_london"] = ((hour >= 7) & (hour <= 15)).astype(float)
    feat["is_ny"] = ((hour >= 12) & (hour <= 20)).astype(float)
    feat["is_overlap"] = ((hour >= 12) & (hour <= 15)).astype(float)

    # 6. Causal intermarket features (XAGUSD, EURUSD, USDJPY, US500)
    intermarket_cols: list[str] = []
    for sym in config.INTERMARKET_SYMBOLS:
        if sym not in intermarket_h1:
            raise KeyError(f"Missing intermarket dataset for {sym}")
        prefix = sym.lower()
        im_feat = _prepare_intermarket_features(intermarket_h1[sym], prefix=prefix)
        feat = pd.merge_asof(
            feat,
            im_feat,
            on="time",
            direction="backward",
            tolerance=pd.Timedelta(hours=72),
        )
        new_cols = [f"{prefix}_ret_1", f"{prefix}_ret_6", f"{prefix}_ret_24"]
        intermarket_cols.extend(new_cols)
        feat[new_cols] = feat[new_cols].ffill(limit=6)
        feat[f"{prefix}_close_tmp"] = feat[f"{prefix}_close_tmp"].ffill(limit=6)

    feat["usd_proxy_ret_6"] = (-feat["eurusd_ret_6"] + feat["usdjpy_ret_6"]) / 2.0
    feat["usd_proxy_ret_24"] = (-feat["eurusd_ret_24"] + feat["usdjpy_ret_24"]) / 2.0

    # Gold/Silver ratio z-score (48-bar rolling)
    xau_xag_log = np.log(feat["close"] / (feat["xagusd_close_tmp"] + 1e-12))
    xau_xag_mean = xau_xag_log.rolling(48, min_periods=48).mean()
    xau_xag_std = xau_xag_log.rolling(48, min_periods=48).std()
    feat["xau_xag_zscore_48"] = (xau_xag_log - xau_xag_mean) / (xau_xag_std + 1e-9)

    # 48-bar rolling correlations against XAUUSD H1 log-return
    feat["corr_xau_eurusd_48"] = feat["ret_1"].rolling(48, min_periods=36).corr(feat["eurusd_ret_1"])
    feat["corr_xau_usdjpy_48"] = feat["ret_1"].rolling(48, min_periods=36).corr(feat["usdjpy_ret_1"])
    feat["corr_xau_us500_48"] = feat["ret_1"].rolling(48, min_periods=36).corr(feat["us500_ret_1"])

    tmp_cols = [f"{sym.lower()}_close_tmp" for sym in config.INTERMARKET_SYMBOLS]
    feat = feat.drop(columns=tmp_cols + ["close_time"])

    if drop_na:
        feature_cols = get_feature_columns(feat)
        feat = feat.dropna(subset=feature_cols + ["atr_14"]).reset_index(drop=True)

    return feat
