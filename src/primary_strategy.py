"""Primary Strategies (Phase 2 Donchian24 & Phase 3 EMA+ADX) and Causal Meta-Features."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def generate_primary_signals(
    df: pd.DataFrame,
    window: int = config.PRIMARY_DONCHIAN_WINDOW,
    start_hour: int = config.ACTIVE_SESSION_START_UTC,
    end_hour: int = config.ACTIVE_SESSION_END_UTC,
) -> pd.DataFrame:
    """Generate strictly causal Donchian breakout candidate signals in active UTC hours."""
    prev_high_24 = df["high"].shift(1).rolling(window, min_periods=window).max()
    prev_low_24 = df["low"].shift(1).rolling(window, min_periods=window).min()

    hours = df["time"].dt.hour
    is_active = (hours >= start_hour) & (hours <= end_hour)

    close = df["close"].astype(float)
    atr = df["atr_14"].astype(float)

    primary_side = np.where(
        is_active & (close > prev_high_24),
        1,
        np.where(is_active & (close < prev_low_24), -1, 0),
    )

    breakout_level = np.where(
        primary_side == 1,
        prev_high_24,
        np.where(primary_side == -1, prev_low_24, np.nan),
    )
    breakout_margin_atr = np.where(
        primary_side == 1,
        (close - prev_high_24) / (atr + 1e-12),
        np.where(
            primary_side == -1,
            (prev_low_24 - close) / (atr + 1e-12),
            0.0,
        ),
    )
    range24_atr = (prev_high_24 - prev_low_24) / (atr + 1e-12)

    return pd.DataFrame(
        {
            "primary_side": primary_side.astype(int),
            "prev_high_24": prev_high_24.astype(float),
            "prev_low_24": prev_low_24.astype(float),
            "breakout_level": breakout_level.astype(float),
            "breakout_margin_atr": breakout_margin_atr.astype(float),
            "range24_atr": range24_atr.astype(float),
            "is_active_session": is_active.astype(bool),
        },
        index=df.index,
    )


def build_meta_features(
    df: pd.DataFrame,
    primary_df: pd.DataFrame,
    side_override: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build 35 strictly causal, side-aligned & regime features for Phase 2 Meta-Labeling."""
    if side_override is None:
        side = primary_df["primary_side"].astype(float)
        margin_atr = primary_df["breakout_margin_atr"].astype(float)
    else:
        if side_override not in (-1, 1):
            raise ValueError(f"side_override must be -1, 1, or None; got {side_override}")
        side = pd.Series(float(side_override), index=df.index)
        close = df["close"].astype(float)
        atr = df["atr_14"].astype(float)
        if side_override == 1:
            margin_atr = (close - primary_df["prev_high_24"]) / (atr + 1e-12)
        else:
            margin_atr = (primary_df["prev_low_24"] - close) / (atr + 1e-12)

    meta = pd.DataFrame(
        {
            # 20 Directional side-aligned features
            "side": side,
            "aligned_d1_trend": side * df["d1_ema_diff_atr"],
            "aligned_d1_close_ema50": side * df["d1_close_vs_ema50_atr"],
            "aligned_d1_ret_5": side * df["d1_ret_5"],
            "aligned_h4_trend": side * df["h4_ema_diff_atr"],
            "aligned_h4_close_ema50": side * df["h4_close_vs_ema50_atr"],
            "aligned_h4_ret_3": side * df["h4_ret_3"],
            "aligned_h1_trend": side * df["ema20_vs_ema50_atr"],
            "aligned_h1_close_ema20": side * df["close_vs_ema20_atr"],
            "aligned_h1_ret_6": side * df["ret_6"],
            "aligned_h1_ret_24": side * df["ret_24"],
            "aligned_rsi_14": side * (df["rsi_14"] - 50.0),
            "aligned_macd_hist": side * df["macd_hist_norm"],
            "aligned_body_ratio": side * df["body_ratio"],
            "breakout_margin_atr": margin_atr,
            "aligned_usd_proxy_6": -side * df["usd_proxy_ret_6"],
            "aligned_usd_proxy_24": -side * df["usd_proxy_ret_24"],
            "aligned_xag_ret_6": side * df["xagusd_ret_6"],
            "aligned_xag_ret_24": side * df["xagusd_ret_24"],
            "aligned_us500_ret_6": side * df["us500_ret_6"],
            # 15 Regime, volatility, squeeze & session features
            "range24_atr": primary_df["range24_atr"],
            "atr_pct": df["atr_pct"],
            "vol_ratio": df["vol_ratio"],
            "adx_14": df["adx_14"],
            "h4_adx_14": df["h4_adx_14"],
            "rel_tick_vol": df["rel_tick_vol"],
            "hour_sin": df["hour_sin"],
            "hour_cos": df["hour_cos"],
            "is_london": df["is_london"],
            "is_ny": df["is_ny"],
            "is_overlap": df["is_overlap"],
            "xau_xag_zscore_48": df["xau_xag_zscore_48"],
            "corr_xau_eurusd_48": df["corr_xau_eurusd_48"],
            "corr_xau_usdjpy_48": df["corr_xau_usdjpy_48"],
            "corr_xau_us500_48": df["corr_xau_us500_48"],
        },
        index=df.index,
    )
    return meta, list(meta.columns)


def generate_ema_adx_signals(
    df: pd.DataFrame,
    adx_min: float = config.PHASE3_ADX_MIN,
) -> pd.DataFrame:
    """Phase 3 strictly causal EMA + ADX MTF primary signals and regime metrics."""
    ema_h1 = df["ema20_vs_ema50_atr"].astype(float)
    ema_h4 = df["h4_ema_diff_atr"].astype(float)
    adx_14 = df["adx_14"].astype(float)

    buy_cond = (ema_h1 > 0.0) & (ema_h4 > 0.0) & (adx_14 > adx_min)
    sell_cond = (ema_h1 < 0.0) & (ema_h4 < 0.0) & (adx_14 > adx_min)
    primary_side = np.where(buy_cond, 1, np.where(sell_cond, -1, 0))

    close = df["close"].astype(float)
    abs_diff = close.diff().abs()
    er_24 = (close - close.shift(24)).abs() / (abs_diff.rolling(24, min_periods=24).sum() + 1e-12)
    er_72 = (close - close.shift(72)).abs() / (abs_diff.rolling(72, min_periods=72).sum() + 1e-12)

    atr = df["atr_14"].astype(float)
    atr_mean_100 = atr.rolling(100, min_periods=50).mean()
    atr_std_100 = atr.rolling(100, min_periods=50).std()
    atr_zscore_100 = (atr - atr_mean_100) / (atr_std_100 + 1e-12)

    trend_sign = np.sign(ema_h1.to_numpy(dtype=float))
    trend_age = np.zeros(len(df), dtype=float)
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

    return pd.DataFrame(
        {
            "primary_side": primary_side.astype(int),
            "efficiency_ratio_24": er_24.astype(float),
            "efficiency_ratio_72": er_72.astype(float),
            "atr_zscore_100": atr_zscore_100.astype(float),
            "trend_age_h1": pd.Series(trend_age, index=df.index, dtype=float),
        },
        index=df.index,
    )


def build_ema_meta_features(
    df: pd.DataFrame,
    primary_df: pd.DataFrame,
    side_override: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build 39 strictly causal side-aligned + regime features for Phase 3 EMA+ADX Meta-Labeling."""
    if side_override is None:
        side = primary_df["primary_side"].astype(float)
    else:
        if side_override not in (-1, 1):
            raise ValueError(f"side_override must be -1, 1, or None; got {side_override}")
        side = pd.Series(float(side_override), index=df.index)

    meta = pd.DataFrame(
        {
            # 21 Directional side-aligned features
            "side": side,
            "aligned_d1_trend": side * df["d1_ema_diff_atr"],
            "aligned_d1_close_ema50": side * df["d1_close_vs_ema50_atr"],
            "aligned_d1_ret_5": side * df["d1_ret_5"],
            "aligned_h4_trend": side * df["h4_ema_diff_atr"],
            "aligned_h4_close_ema50": side * df["h4_close_vs_ema50_atr"],
            "aligned_h4_ret_3": side * df["h4_ret_3"],
            "aligned_h1_trend": side * df["ema20_vs_ema50_atr"],
            "aligned_h1_close_ema20": side * df["close_vs_ema20_atr"],
            "aligned_h1_close_ema50": side * df["close_vs_ema50_atr"],
            "aligned_h1_close_ema200": side * df["close_vs_ema200_atr"],
            "aligned_h1_ret_6": side * df["ret_6"],
            "aligned_h1_ret_24": side * df["ret_24"],
            "aligned_rsi_14": side * (df["rsi_14"] - 50.0),
            "aligned_macd_hist": side * df["macd_hist_norm"],
            "aligned_body_ratio": side * df["body_ratio"],
            "aligned_usd_proxy_6": -side * df["usd_proxy_ret_6"],
            "aligned_usd_proxy_24": -side * df["usd_proxy_ret_24"],
            "aligned_xag_ret_6": side * df["xagusd_ret_6"],
            "aligned_xag_ret_24": side * df["xagusd_ret_24"],
            "aligned_us500_ret_6": side * df["us500_ret_6"],
            # 18 Regime, efficiency, volatility & session features
            "efficiency_ratio_24": primary_df["efficiency_ratio_24"],
            "efficiency_ratio_72": primary_df["efficiency_ratio_72"],
            "atr_zscore_100": primary_df["atr_zscore_100"],
            "trend_age_h1": primary_df["trend_age_h1"],
            "atr_pct": df["atr_pct"],
            "vol_ratio": df["vol_ratio"],
            "adx_14": df["adx_14"],
            "h4_adx_14": df["h4_adx_14"],
            "rel_tick_vol": df["rel_tick_vol"],
            "hour_sin": df["hour_sin"],
            "hour_cos": df["hour_cos"],
            "is_london": df["is_london"],
            "is_ny": df["is_ny"],
            "is_overlap": df["is_overlap"],
            "xau_xag_zscore_48": df["xau_xag_zscore_48"],
            "corr_xau_eurusd_48": df["corr_xau_eurusd_48"],
            "corr_xau_usdjpy_48": df["corr_xau_usdjpy_48"],
            "corr_xau_us500_48": df["corr_xau_us500_48"],
        },
        index=df.index,
    )
    return meta, list(meta.columns)


def _compute_causal_regime_metrics(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute causal efficiency ratios (24/72) and ATR z-score (100)."""
    close = df["close"].astype(float)
    abs_diff = close.diff().abs()
    er_24 = (close - close.shift(24)).abs() / (
        abs_diff.rolling(24, min_periods=24).sum() + 1e-12
    )
    er_72 = (close - close.shift(72)).abs() / (
        abs_diff.rolling(72, min_periods=72).sum() + 1e-12
    )
    atr = df["atr_14"].astype(float)
    atr_mean_100 = atr.rolling(100, min_periods=50).mean()
    atr_std_100 = atr.rolling(100, min_periods=50).std()
    atr_zscore_100 = (atr - atr_mean_100) / (atr_std_100 + 1e-12)
    return er_24.astype(float), er_72.astype(float), atr_zscore_100.astype(float)


def generate_mean_reversion_signals(
    df: pd.DataFrame,
    adx_max: float = config.MR_ADX_MAX,
    bb_window: int = config.MR_BB_WINDOW,
    zscore_min: float = config.MR_ZSCORE_MIN,
    rsi_low: float = config.MR_RSI_LOW,
    rsi_high: float = config.MR_RSI_HIGH,
) -> pd.DataFrame:
    """Strictly causal Mean-Reversion H1 signals targeting low-ADX sideways extremes."""
    close = df["close"].astype(float)
    atr = df["atr_14"].astype(float)
    adx_14 = df["adx_14"].astype(float)
    rsi_14 = df["rsi_14"].astype(float)

    sma = close.rolling(bb_window, min_periods=bb_window).mean()
    std = close.rolling(bb_window, min_periods=bb_window).std(ddof=0)
    bb_zscore_20 = (close - sma) / (std + 1e-12)
    bb_width_atr = (4.0 * std) / (atr + 1e-12)

    er_24, er_72, atr_zscore_100 = _compute_causal_regime_metrics(df)

    buy_cond = (adx_14 <= adx_max) & (bb_zscore_20 <= -zscore_min) & (rsi_14 <= rsi_low)
    sell_cond = (adx_14 <= adx_max) & (bb_zscore_20 >= zscore_min) & (rsi_14 >= rsi_high)
    primary_side = np.where(buy_cond, 1, np.where(sell_cond, -1, 0))

    return pd.DataFrame(
        {
            "primary_side": primary_side.astype(int),
            "bb_zscore_20": bb_zscore_20.astype(float),
            "bb_width_atr": bb_width_atr.astype(float),
            "efficiency_ratio_24": er_24,
            "efficiency_ratio_72": er_72,
            "atr_zscore_100": atr_zscore_100,
        },
        index=df.index,
    )


def build_mean_reversion_meta_features(
    df: pd.DataFrame,
    mr_primary_df: pd.DataFrame,
    side_override: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal exhaustion, rejection, and regime meta-features for Mean-Reversion H1."""
    if side_override is None:
        side = mr_primary_df["primary_side"].astype(float)
    else:
        if side_override not in (-1, 1):
            raise ValueError(f"side_override must be -1, 1, or None; got {side_override}")
        side = pd.Series(float(side_override), index=df.index)

    is_buy = side >= 0.0
    aligned_rejection_wick = pd.Series(
        np.where(is_buy, df["lower_wick_ratio"], df["upper_wick_ratio"]),
        index=df.index,
        dtype=float,
    )
    dist_range24_edge_atr = pd.Series(
        np.where(is_buy, df["dist_low24_atr"], df["dist_high24_atr"]),
        index=df.index,
        dtype=float,
    )
    dist_range72_edge_atr = pd.Series(
        np.where(is_buy, df["dist_low72_atr"], df["dist_high72_atr"]),
        index=df.index,
        dtype=float,
    )

    meta = pd.DataFrame(
        {
            # Stretch / exhaustion (positive values indicate deeper stretch in fade direction)
            "side": side,
            "fade_bb_zscore_20": -side * mr_primary_df["bb_zscore_20"],
            "fade_close_ema20_atr": -side * df["close_vs_ema20_atr"],
            "fade_close_ema50_atr": -side * df["close_vs_ema50_atr"],
            "fade_rsi_14": -side * (df["rsi_14"] - 50.0),
            "fade_stoch_k_14": -side * (df["stoch_k_14"] - 50.0),
            "fade_ret_1": -side * df["ret_1"],
            "fade_ret_3": -side * df["ret_3"],
            "fade_ret_6": -side * df["ret_6"],
            "fade_ret_12": -side * df["ret_12"],
            "fade_macd_hist": -side * df["macd_hist_norm"],
            # Rejection & range edge microstructure
            "aligned_rejection_wick": aligned_rejection_wick,
            "aligned_body_ratio": side * df["body_ratio"],
            "aligned_close_pos": side * (df["close_pos_in_bar"] - 0.5),
            "dist_range24_edge_atr": dist_range24_edge_atr,
            "dist_range72_edge_atr": dist_range72_edge_atr,
            # Higher-timeframe alignment
            "aligned_h1_trend": side * df["ema20_vs_ema50_atr"],
            "aligned_h4_trend": side * df["h4_ema_diff_atr"],
            "aligned_h4_close_ema50": side * df["h4_close_vs_ema50_atr"],
            "aligned_h4_ret_3": side * df["h4_ret_3"],
            "aligned_d1_trend": side * df["d1_ema_diff_atr"],
            "aligned_d1_close_ema50": side * df["d1_close_vs_ema50_atr"],
            "aligned_d1_ret_5": side * df["d1_ret_5"],
            # Intermarket alignment
            "aligned_usd_proxy_6": -side * df["usd_proxy_ret_6"],
            "aligned_usd_proxy_24": -side * df["usd_proxy_ret_24"],
            "aligned_xag_ret_6": side * df["xagusd_ret_6"],
            "aligned_xag_ret_24": side * df["xagusd_ret_24"],
            "aligned_us500_ret_6": side * df["us500_ret_6"],
            # Regime, volatility & session
            "bb_width_atr": mr_primary_df["bb_width_atr"],
            "efficiency_ratio_24": mr_primary_df["efficiency_ratio_24"],
            "efficiency_ratio_72": mr_primary_df["efficiency_ratio_72"],
            "atr_zscore_100": mr_primary_df["atr_zscore_100"],
            "atr_pct": df["atr_pct"],
            "vol_ratio": df["vol_ratio"],
            "adx_14": df["adx_14"],
            "h4_adx_14": df["h4_adx_14"],
            "rel_tick_vol": df["rel_tick_vol"],
            "hour_sin": df["hour_sin"],
            "hour_cos": df["hour_cos"],
            "is_london": df["is_london"],
            "is_ny": df["is_ny"],
            "is_overlap": df["is_overlap"],
            "xau_xag_zscore_48": df["xau_xag_zscore_48"],
            "corr_xau_eurusd_48": df["corr_xau_eurusd_48"],
            "corr_xau_usdjpy_48": df["corr_xau_usdjpy_48"],
            "corr_xau_us500_48": df["corr_xau_us500_48"],
        },
        index=df.index,
    )
    return meta, list(meta.columns)


def generate_session_breakout_signals(
    df: pd.DataFrame,
    asia_start_utc: int = config.SB_ASIA_START_UTC,
    asia_end_utc: int = config.SB_ASIA_END_UTC,
    breakout_start_utc: int = config.SB_BREAKOUT_START_UTC,
    breakout_end_utc: int = config.SB_BREAKOUT_END_UTC,
    min_asia_bars: int = config.SB_MIN_ASIA_BARS,
) -> pd.DataFrame:
    """Strictly causal London/NY Session Breakout H1 signals off the same-day Asian range."""
    ts_idx = pd.DatetimeIndex(df["time"])
    if ts_idx.tz is None:
        ts_idx = ts_idx.tz_localize("UTC")
    else:
        ts_idx = ts_idx.tz_convert("UTC")

    utc_days = ts_idx.floor("D").asi8
    hours = ts_idx.hour.to_numpy()
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].astype(float)
    atrs = df["atr_14"].astype(float)

    n = len(df)
    asia_high = np.full(n, np.nan, dtype=float)
    asia_low = np.full(n, np.nan, dtype=float)
    asia_cnt = np.zeros(n, dtype=int)

    cur_day = None
    cur_high = -np.inf
    cur_low = np.inf
    cur_cnt = 0

    for i in range(n):
        d = utc_days[i]
        if d != cur_day:
            cur_day = d
            cur_high = -np.inf
            cur_low = np.inf
            cur_cnt = 0
        if asia_start_utc <= hours[i] <= asia_end_utc:
            if np.isfinite(highs[i]) and np.isfinite(lows[i]):
                cur_high = max(cur_high, float(highs[i]))
                cur_low = min(cur_low, float(lows[i]))
                cur_cnt += 1
        if cur_cnt > 0:
            asia_high[i] = cur_high
            asia_low[i] = cur_low
            asia_cnt[i] = cur_cnt

    asia_high_s = pd.Series(asia_high, index=df.index, dtype=float)
    asia_low_s = pd.Series(asia_low, index=df.index, dtype=float)
    asia_range = asia_high_s - asia_low_s
    asia_range_atr = pd.Series(
        np.where(np.isfinite(asia_range) & (asia_range > 0.0), asia_range / (atrs + 1e-12), 0.0),
        index=df.index,
        dtype=float,
    )

    prev_close = closes.shift(1)
    in_window = (
        (hours >= breakout_start_utc)
        & (hours <= breakout_end_utc)
        & (asia_cnt >= min_asia_bars)
        & np.isfinite(asia_high)
        & (asia_range.to_numpy() > 0.0)
    )
    buy_cond = in_window & (closes > asia_high_s) & (prev_close <= asia_high_s)
    sell_cond = in_window & (closes < asia_low_s) & (prev_close >= asia_low_s)
    primary_side = np.where(buy_cond, 1, np.where(sell_cond, -1, 0))

    breakout_margin_atr = np.where(
        primary_side == 1,
        (closes - asia_high_s) / (atrs + 1e-12),
        np.where(primary_side == -1, (asia_low_s - closes) / (atrs + 1e-12), 0.0),
    )
    er_24, er_72, atr_zscore_100 = _compute_causal_regime_metrics(df)

    return pd.DataFrame(
        {
            "primary_side": primary_side.astype(int),
            "asia_high": asia_high_s,
            "asia_low": asia_low_s,
            "asia_range_atr": asia_range_atr,
            "breakout_margin_atr": pd.Series(breakout_margin_atr, index=df.index, dtype=float).fillna(0.0),
            "efficiency_ratio_24": er_24,
            "efficiency_ratio_72": er_72,
            "atr_zscore_100": atr_zscore_100,
        },
        index=df.index,
    )


def build_session_breakout_meta_features(
    df: pd.DataFrame,
    sb_primary_df: pd.DataFrame,
    side_override: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal side-aligned + regime meta-features for London/NY Session Breakout H1."""
    if side_override is None:
        side = sb_primary_df["primary_side"].astype(float)
        margin_atr = sb_primary_df["breakout_margin_atr"].astype(float)
    else:
        if side_override not in (-1, 1):
            raise ValueError(f"side_override must be -1, 1, or None; got {side_override}")
        side = pd.Series(float(side_override), index=df.index)
        close = df["close"].astype(float)
        atr = df["atr_14"].astype(float)
        if side_override == 1:
            margin_atr = ((close - sb_primary_df["asia_high"]) / (atr + 1e-12)).fillna(0.0)
        else:
            margin_atr = ((sb_primary_df["asia_low"] - close) / (atr + 1e-12)).fillna(0.0)

    ts_idx = pd.DatetimeIndex(df["time"])
    if ts_idx.tz is None:
        ts_idx = ts_idx.tz_localize("UTC")
    else:
        ts_idx = ts_idx.tz_convert("UTC")
    hours = pd.Series(ts_idx.hour.astype(float), index=df.index)

    breakout_bar_range_atr = (df["high"].astype(float) - df["low"].astype(float)) / (
        df["atr_14"].astype(float) + 1e-12
    )
    aligned_rejection_wick = pd.Series(
        np.where(side >= 0.0, df["upper_wick_ratio"], df["lower_wick_ratio"]),
        index=df.index,
        dtype=float,
    )

    meta = pd.DataFrame(
        {
            # Breakout microstructure
            "side": side,
            "asia_range_atr": sb_primary_df["asia_range_atr"],
            "breakout_margin_atr": margin_atr,
            "breakout_bar_range_atr": breakout_bar_range_atr,
            "aligned_body_ratio": side * df["body_ratio"],
            "aligned_rejection_wick": aligned_rejection_wick,
            "aligned_close_pos": side * (df["close_pos_in_bar"] - 0.5),
            "hours_since_london_open": hours - 7.0,
            "is_london_open": ((hours >= 7.0) & (hours <= 10.0)).astype(float),
            "is_ny_open": ((hours >= 12.0) & (hours <= 15.0)).astype(float),
            # MTF & H1 trend alignment
            "aligned_d1_trend": side * df["d1_ema_diff_atr"],
            "aligned_d1_close_ema50": side * df["d1_close_vs_ema50_atr"],
            "aligned_d1_ret_5": side * df["d1_ret_5"],
            "aligned_h4_trend": side * df["h4_ema_diff_atr"],
            "aligned_h4_close_ema50": side * df["h4_close_vs_ema50_atr"],
            "aligned_h4_ret_3": side * df["h4_ret_3"],
            "aligned_h1_trend": side * df["ema20_vs_ema50_atr"],
            "aligned_h1_close_ema20": side * df["close_vs_ema20_atr"],
            "aligned_h1_close_ema50": side * df["close_vs_ema50_atr"],
            "aligned_h1_close_ema200": side * df["close_vs_ema200_atr"],
            "aligned_h1_ret_6": side * df["ret_6"],
            "aligned_h1_ret_24": side * df["ret_24"],
            "aligned_rsi_14": side * (df["rsi_14"] - 50.0),
            "aligned_macd_hist": side * df["macd_hist_norm"],
            # Intermarket alignment
            "aligned_usd_proxy_6": -side * df["usd_proxy_ret_6"],
            "aligned_usd_proxy_24": -side * df["usd_proxy_ret_24"],
            "aligned_xag_ret_6": side * df["xagusd_ret_6"],
            "aligned_xag_ret_24": side * df["xagusd_ret_24"],
            "aligned_us500_ret_6": side * df["us500_ret_6"],
            # Regime, volatility & session
            "efficiency_ratio_24": sb_primary_df["efficiency_ratio_24"],
            "efficiency_ratio_72": sb_primary_df["efficiency_ratio_72"],
            "atr_zscore_100": sb_primary_df["atr_zscore_100"],
            "atr_pct": df["atr_pct"],
            "vol_ratio": df["vol_ratio"],
            "adx_14": df["adx_14"],
            "h4_adx_14": df["h4_adx_14"],
            "rel_tick_vol": df["rel_tick_vol"],
            "hour_sin": df["hour_sin"],
            "hour_cos": df["hour_cos"],
            "is_london": df["is_london"],
            "is_ny": df["is_ny"],
            "is_overlap": df["is_overlap"],
            "xau_xag_zscore_48": df["xau_xag_zscore_48"],
            "corr_xau_eurusd_48": df["corr_xau_eurusd_48"],
            "corr_xau_usdjpy_48": df["corr_xau_usdjpy_48"],
            "corr_xau_us500_48": df["corr_xau_us500_48"],
        },
        index=df.index,
    )
    return meta, list(meta.columns)


def generate_trend_pullback_signals(
    df: pd.DataFrame,
    rsi_buy_max: float = config.PB_RSI_BUY_MAX,
    rsi_sell_min: float = config.PB_RSI_SELL_MIN,
) -> pd.DataFrame:
    """Strictly causal Trend-Pullback H1 signals aligned with D1 + H4 macro trend."""
    d1_ema = df["d1_ema_diff_atr"].astype(float)
    h4_ema = df["h4_ema_diff_atr"].astype(float)
    close_vs_ema20 = df["close_vs_ema20_atr"].astype(float)
    rsi_14 = df["rsi_14"].astype(float)

    buy_cond = (d1_ema > 0.0) & (h4_ema > 0.0) & (close_vs_ema20 < 0.0) & (rsi_14 <= rsi_buy_max)
    sell_cond = (d1_ema < 0.0) & (h4_ema < 0.0) & (close_vs_ema20 > 0.0) & (rsi_14 >= rsi_sell_min)
    primary_side = np.where(buy_cond, 1, np.where(sell_cond, -1, 0))

    pullback_depth_atr = np.where(
        primary_side == 1,
        -close_vs_ema20,
        np.where(primary_side == -1, close_vs_ema20, 0.0),
    )
    er_24, er_72, atr_zscore_100 = _compute_causal_regime_metrics(df)

    return pd.DataFrame(
        {
            "primary_side": primary_side.astype(int),
            "pullback_depth_atr": pd.Series(pullback_depth_atr, index=df.index, dtype=float),
            "efficiency_ratio_24": er_24,
            "efficiency_ratio_72": er_72,
            "atr_zscore_100": atr_zscore_100,
        },
        index=df.index,
    )


def build_trend_pullback_meta_features(
    df: pd.DataFrame,
    pb_primary_df: pd.DataFrame,
    side_override: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal side-aligned meta-features for Trend-Pullback H1."""
    if side_override is None:
        side = pb_primary_df["primary_side"].astype(float)
        pullback_depth = pb_primary_df["pullback_depth_atr"].astype(float)
    else:
        if side_override not in (-1, 1):
            raise ValueError(f"side_override must be -1, 1, or None; got {side_override}")
        side = pd.Series(float(side_override), index=df.index)
        pullback_depth = -float(side_override) * df["close_vs_ema20_atr"].astype(float)

    aligned_rejection_wick = pd.Series(
        np.where(side >= 0.0, df["lower_wick_ratio"], df["upper_wick_ratio"]),
        index=df.index,
        dtype=float,
    )

    meta = pd.DataFrame(
        {
            # Higher-timeframe macro trend strength
            "side": side,
            "aligned_d1_trend": side * df["d1_ema_diff_atr"],
            "aligned_d1_close_ema50": side * df["d1_close_vs_ema50_atr"],
            "aligned_d1_ret_5": side * df["d1_ret_5"],
            "aligned_h4_trend": side * df["h4_ema_diff_atr"],
            "aligned_h4_close_ema50": side * df["h4_close_vs_ema50_atr"],
            "aligned_h4_ret_3": side * df["h4_ret_3"],
            "aligned_h1_trend": side * df["ema20_vs_ema50_atr"],
            # Pullback depth & momentum exhaustion
            "pullback_depth_atr": pullback_depth,
            "pullback_vs_ema50_atr": -side * df["close_vs_ema50_atr"],
            "pullback_vs_ema200_atr": side * df["close_vs_ema200_atr"],
            "pullback_rsi_14": -side * (df["rsi_14"] - 50.0),
            "pullback_stoch_k_14": -side * (df["stoch_k_14"] - 50.0),
            "aligned_ret_1": side * df["ret_1"],
            "aligned_ret_3": side * df["ret_3"],
            "aligned_ret_6": side * df["ret_6"],
            "aligned_ret_24": side * df["ret_24"],
            "aligned_macd_hist": side * df["macd_hist_norm"],
            # Candle rejection microstructure
            "aligned_rejection_wick": aligned_rejection_wick,
            "aligned_body_ratio": side * df["body_ratio"],
            "aligned_close_pos": side * (df["close_pos_in_bar"] - 0.5),
            # Intermarket alignment
            "aligned_usd_proxy_6": -side * df["usd_proxy_ret_6"],
            "aligned_usd_proxy_24": -side * df["usd_proxy_ret_24"],
            "aligned_xag_ret_6": side * df["xagusd_ret_6"],
            "aligned_xag_ret_24": side * df["xagusd_ret_24"],
            "aligned_us500_ret_6": side * df["us500_ret_6"],
            # Regime, volatility & session
            "efficiency_ratio_24": pb_primary_df["efficiency_ratio_24"],
            "efficiency_ratio_72": pb_primary_df["efficiency_ratio_72"],
            "atr_zscore_100": pb_primary_df["atr_zscore_100"],
            "atr_pct": df["atr_pct"],
            "vol_ratio": df["vol_ratio"],
            "adx_14": df["adx_14"],
            "h4_adx_14": df["h4_adx_14"],
            "rel_tick_vol": df["rel_tick_vol"],
            "hour_sin": df["hour_sin"],
            "hour_cos": df["hour_cos"],
            "is_london": df["is_london"],
            "is_ny": df["is_ny"],
            "is_overlap": df["is_overlap"],
            "xau_xag_zscore_48": df["xau_xag_zscore_48"],
            "corr_xau_eurusd_48": df["corr_xau_eurusd_48"],
            "corr_xau_usdjpy_48": df["corr_xau_usdjpy_48"],
            "corr_xau_us500_48": df["corr_xau_us500_48"],
        },
        index=df.index,
    )
    return meta, list(meta.columns)
