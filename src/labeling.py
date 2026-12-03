"""Triple Barrier and Meta-Labeling for causal intraday XAUUSD setup classification."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _resolve_barrier(
    highs: np.ndarray,
    lows: np.ndarray,
    start_idx: int,
    end_idx: int,
    tp_level: float,
    sl_level: float,
    is_long: bool,
) -> tuple[int, int]:
    """Return (outcome, hit_offset) where outcome is +1 (TP), -1 (SL), 0 (timeout).

    Conservative tie-break: if both SL and TP are touched within the same bar,
    assume SL executes first.
    """
    for offset, j in enumerate(range(start_idx, end_idx)):
        bar_high = highs[j]
        bar_low = lows[j]
        if is_long:
            hit_sl = bar_low <= sl_level
            hit_tp = bar_high >= tp_level
        else:
            hit_sl = bar_high >= sl_level
            hit_tp = bar_low <= tp_level

        if hit_sl:
            return -1, offset
        if hit_tp:
            return 1, offset
    return 0, end_idx - start_idx


def create_triple_barrier_labels(
    df: pd.DataFrame,
    horizon: int = config.HORIZON_BARS,
    tp_mult: float = config.TP_ATR_MULT,
    sl_mult: float = config.SL_ATR_MULT,
) -> pd.Series:
    """Create Triple Barrier labels: 0=HOLD, 1=BUY, 2=SELL, NaN on tail.

    Entry occurs at open[i + 1] using atr_14[i] known at bar i close.
    """
    n = len(df)
    labels = np.full(n, np.nan, dtype=float)
    if n <= horizon:
        return pd.Series(labels, index=df.index, name="label")

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atrs = df["atr_14"].to_numpy(dtype=float)

    for i in range(n - horizon):
        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0.0:
            continue

        entry = opens[i + 1]
        start_idx = i + 1
        end_idx = i + 1 + horizon

        long_out, long_off = _resolve_barrier(
            highs,
            lows,
            start_idx,
            end_idx,
            tp_level=entry + tp_mult * atr,
            sl_level=entry - sl_mult * atr,
            is_long=True,
        )
        short_out, short_off = _resolve_barrier(
            highs,
            lows,
            start_idx,
            end_idx,
            tp_level=entry - tp_mult * atr,
            sl_level=entry + sl_mult * atr,
            is_long=False,
        )

        long_win = long_out == 1
        short_win = short_out == 1

        if long_win and not short_win:
            labels[i] = 1.0
        elif short_win and not long_win:
            labels[i] = 2.0
        elif long_win and short_win:
            if long_off < short_off:
                labels[i] = 1.0
            elif short_off < long_off:
                labels[i] = 2.0
            else:
                labels[i] = 0.0
        else:
            labels[i] = 0.0

    return pd.Series(labels, index=df.index, name="label")


def create_meta_labels(
    df: pd.DataFrame,
    primary_side: pd.Series | np.ndarray,
    horizon: int = config.HORIZON_BARS,
    tp_mult: float = config.TP_ATR_MULT,
    sl_mult: float = config.SL_ATR_MULT,
    min_spread_usd: float = config.MIN_SPREAD_USD,
    slippage_per_side: float = config.SLIPPAGE_USD_PER_SIDE,
    point_value: float = config.POINT_VALUE,
    swap_per_oz_per_night: float = 0.0,
    close_before_weekend: bool = False,
    friday_cutoff_utc: int = config.FRIDAY_CUTOFF_UTC_HOUR,
    be_trigger_atr: float | None = None,
) -> pd.DataFrame:
    """Create binary meta-labels (1=net profitable after spread, slippage & optional swap, 0=loss)."""
    n = len(df)
    meta_label = np.full(n, np.nan, dtype=float)
    meta_r_mult = np.full(n, np.nan, dtype=float)

    if n <= horizon:
        return pd.DataFrame(
            {"meta_label": meta_label, "meta_r_mult": meta_r_mult},
            index=df.index,
        )

    ts_idx = pd.DatetimeIndex(df["time"])
    if ts_idx.tz is None:
        ts_idx = ts_idx.tz_localize("UTC")
    else:
        ts_idx = ts_idx.tz_convert("UTC")
    dows = ts_idx.day_of_week.to_numpy()
    hours = ts_idx.hour.to_numpy()
    utc_days = (ts_idx.normalize() - pd.Timestamp("1970-01-01", tz="UTC")).days.to_numpy()

    sides = np.asarray(primary_side, dtype=int)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    spreads = df["spread"].to_numpy(dtype=float)
    atrs = df["atr_14"].to_numpy(dtype=float)

    for i in range(n - horizon):
        side = sides[i]
        if side == 0:
            continue
        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0.0:
            continue

        entry_idx = i + 1
        if close_before_weekend:
            if dows[entry_idx] >= 5 or (dows[entry_idx] == 4 and hours[entry_idx] >= friday_cutoff_utc):
                continue

        raw_entry = opens[entry_idx]
        spread_usd = max(float(spreads[entry_idx]) * point_value, min_spread_usd)
        half_cost = spread_usd / 2.0 + slippage_per_side

        sl_dist = sl_mult * atr
        tp_dist = tp_mult * atr
        is_long = side == 1

        if is_long:
            eff_entry = raw_entry + half_cost
            sl_level = raw_entry - sl_dist
            tp_level = raw_entry + tp_dist
        else:
            eff_entry = raw_entry - half_cost
            sl_level = raw_entry + sl_dist
            tp_level = raw_entry - tp_dist

        last_idx = i + horizon
        exit_idx = last_idx
        raw_exit = closes[last_idx]

        be_armed = False
        be_trigger_dist = (
            float(be_trigger_atr) * atr
            if (be_trigger_atr is not None and be_trigger_atr > 0.0)
            else None
        )
        be_lock_price = (
            raw_entry + 2.0 * half_cost if is_long else raw_entry - 2.0 * half_cost
        )

        for j in range(entry_idx, last_idx + 1):
            if is_long:
                hit_sl = lows[j] <= sl_level
                hit_tp = highs[j] >= tp_level
            else:
                hit_sl = highs[j] >= sl_level
                hit_tp = lows[j] <= tp_level

            if hit_sl:
                exit_idx = j
                raw_exit = sl_level
                break
            if hit_tp:
                exit_idx = j
                raw_exit = tp_level
                break
            if close_before_weekend and dows[j] == 4 and hours[j] >= friday_cutoff_utc:
                exit_idx = j
                raw_exit = closes[j]
                break
            if be_trigger_dist is not None and not be_armed:
                reached_be = (
                    highs[j] >= raw_entry + be_trigger_dist
                    if is_long
                    else lows[j] <= raw_entry - be_trigger_dist
                )
                if reached_be:
                    be_armed = True
                    sl_level = be_lock_price

        if is_long:
            eff_exit = raw_exit - half_cost
            net_pnl_per_oz = eff_exit - eff_entry
        else:
            eff_exit = raw_exit + half_cost
            net_pnl_per_oz = eff_entry - eff_exit

        if swap_per_oz_per_night > 0.0:
            nights = max(0, int(utc_days[exit_idx] - utc_days[entry_idx]))
            net_pnl_per_oz -= nights * swap_per_oz_per_night

        meta_label[i] = 1.0 if net_pnl_per_oz > 0.0 else 0.0
        meta_r_mult[i] = net_pnl_per_oz / sl_dist

    return pd.DataFrame(
        {"meta_label": meta_label, "meta_r_mult": meta_r_mult},
        index=df.index,
    )
