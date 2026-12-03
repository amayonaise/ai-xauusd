"""Strictly causal local walk-forward ablation suite across Experiments #1-#5:

  - Exp #1 Fair Check: Flat 1% risk & prob_sizing comparison (seed42 vs bag10 vs bag10_temp)
  - Exp #2 Time-Decay & Rolling Windows (hl=2y, hl=3y, rolling 3y, rolling 4y) on 10 seeds
  - Exp #3 Direct Expected-R (E[R]) Regression (10-seed Huber LGBMRegressor)
  - Exp #4 Asymmetric BUY vs SELL (Rules + Dedicated BUY/SELL 10-seed models)
  - Exp #5 Non-Trailing Trade Management (BE locks, 12h/18h early cut, 50% partial TP + BE)

Zero production files are modified.
"""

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
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.backtester import BacktestResult, _compute_summary, run_backtest
from src.model import _deduplicate_candidate_positions, _make_phase3_lgbm_classifier
from scripts.train_phase4_bagging_calibration import (
    _clip_p,
    _fit_predict_lgb,
    _temperature_calibrate,
)
from scripts.train_phase4_feature_pruning import (
    _build_probs_matrix,
    _prepare_dataset,
    _summarize_bt,
    simulate_100_opsi1,
)
from scripts.train_phase4_soft_pruning import _fold_r_consistency

REPORT_PATH = config.MODELS_DIR / "phase4_next_experiments_report.json"

SEEDS_10: list[int] = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
REGRESSOR_THRS: list[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def run_managed_backtest(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    initial_equity: float = config.INITIAL_EQUITY,
    risk_per_trade: float = config.RISK_PER_TRADE,
    horizon: int = config.HORIZON_BARS,
    tp_mult: float = config.TP_ATR_MULT,
    sl_mult: float = config.SL_ATR_MULT,
    min_spread_usd: float = config.MIN_SPREAD_USD,
    slippage_per_side: float = config.SLIPPAGE_USD_PER_SIDE,
    point_value: float = config.POINT_VALUE,
    max_leverage: float = config.MAX_LEVERAGE,
    swap_per_oz_per_night: float = config.SWAP_USD_PER_OZ_PER_NIGHT,
    close_before_weekend: bool = config.CLOSE_BEFORE_WEEKEND,
    friday_cutoff_utc: int = config.FRIDAY_CUTOFF_UTC_HOUR,
    prob_sizing: bool = False,
    be_trigger_atr: float | None = None,
    early_cut_bars: int | None = None,
    partial_tp_atr: float | None = None,
) -> BacktestResult:
    """Backtest matching src.backtester.run_backtest with optional non-trailing management."""
    n = len(df)
    if len(probs) != n:
        raise ValueError(f"Length mismatch: df={n}, probs={len(probs)}")

    ts_idx = pd.DatetimeIndex(df["time"])
    ts_idx = ts_idx.tz_localize("UTC") if ts_idx.tz is None else ts_idx.tz_convert("UTC")
    dows = ts_idx.day_of_week.to_numpy()
    hours = ts_idx.hour.to_numpy()
    utc_days = (ts_idx.normalize() - pd.Timestamp("1970-01-01", tz="UTC")).days.to_numpy()

    times = df["time"].to_numpy()
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    spreads = df["spread"].to_numpy(dtype=float)
    atrs = df["atr_14"].to_numpy(dtype=float)

    equity = float(initial_equity)
    trades: list[dict[str, Any]] = []
    eq_records: list[dict[str, Any]] = []

    i = 0
    while i < n - 1:
        p_buy = float(probs[i, 1])
        p_sell = float(probs[i, 2])
        direction = 0
        confidence = 0.0
        if p_buy >= threshold and p_buy > p_sell:
            direction = 1
            confidence = p_buy
        elif p_sell >= threshold and p_sell > p_buy:
            direction = -1
            confidence = p_sell

        if direction == 0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        entry_idx = i + 1
        if close_before_weekend:
            if dows[entry_idx] >= 5 or (dows[entry_idx] == 4 and hours[entry_idx] >= friday_cutoff_utc):
                eq_records.append({"time": times[i], "equity": equity})
                i += 1
                continue

        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0.0 or equity <= 0.0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        raw_entry = opens[entry_idx]
        spread_usd = max(float(spreads[entry_idx]) * point_value, min_spread_usd)
        half_cost = spread_usd / 2.0 + slippage_per_side
        sl_dist = sl_mult * atr
        tp_dist = tp_mult * atr

        if direction == 1:
            eff_entry = raw_entry + half_cost
            sl_price = raw_entry - sl_dist
            tp_price = raw_entry + tp_dist
        else:
            eff_entry = raw_entry - half_cost
            sl_price = raw_entry + sl_dist
            tp_price = raw_entry - tp_dist

        if prob_sizing:
            frac = float(np.clip((confidence - threshold) / max(config.PROB_SIZING_SPAN, 1e-9), 0.0, 1.0))
            size_mult = config.PROB_SIZING_MIN_MULT + frac * (
                config.PROB_SIZING_MAX_MULT - config.PROB_SIZING_MIN_MULT
            )
            effective_risk = risk_per_trade * size_mult
        else:
            effective_risk = risk_per_trade

        units = min((equity * effective_risk) / sl_dist, (equity * max_leverage) / max(raw_entry, 1e-6))
        if units <= 0.0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        last_idx = min(i + horizon, n - 1)
        exit_idx = last_idx
        raw_exit = closes[last_idx]
        exit_reason = "TIMEOUT"

        be_armed = False
        be_trigger_dist = float(be_trigger_atr) * atr if (be_trigger_atr and be_trigger_atr > 0.0) else None
        be_lock_price = raw_entry + 2.0 * half_cost if direction == 1 else raw_entry - 2.0 * half_cost

        partial_taken = False
        partial_pnl_usd = 0.0
        partial_swap_usd = 0.0
        rem_fraction = 1.0
        partial_trigger_dist = float(partial_tp_atr) * atr if (partial_tp_atr and partial_tp_atr > 0.0) else None

        for j in range(entry_idx, last_idx + 1):
            if direction == 1:
                hit_sl = lows[j] <= sl_price
                hit_tp = highs[j] >= tp_price
            else:
                hit_sl = highs[j] >= sl_price
                hit_tp = lows[j] <= tp_price

            if hit_sl:
                exit_idx = j
                raw_exit = sl_price
                exit_reason = ("PARTIAL_BE" if be_armed else "PARTIAL_SL") if partial_taken else ("BE" if be_armed else "SL")
                break
            if hit_tp:
                exit_idx = j
                raw_exit = tp_price
                exit_reason = "PARTIAL_TP" if partial_taken else "TP"
                break
            if close_before_weekend and dows[j] == 4 and hours[j] >= friday_cutoff_utc:
                exit_idx = j
                raw_exit = closes[j]
                exit_reason = "WEEKEND_CLOSE"
                break

            if (
                partial_trigger_dist is not None
                and not partial_taken
                and (
                    (direction == 1 and closes[j] >= raw_entry + partial_trigger_dist)
                    or (direction == -1 and closes[j] <= raw_entry - partial_trigger_dist)
                )
            ):
                p_exit_eff = (closes[j] - half_cost) if direction == 1 else (closes[j] + half_cost)
                p_per_oz = (p_exit_eff - eff_entry) if direction == 1 else (eff_entry - p_exit_eff)
                p_nights = max(0, int(utc_days[j] - utc_days[entry_idx]))
                p_swap_oz = p_nights * swap_per_oz_per_night if swap_per_oz_per_night > 0.0 else 0.0
                half_units = 0.5 * units
                partial_swap_usd = p_swap_oz * half_units
                partial_pnl_usd = (p_per_oz - p_swap_oz) * half_units
                partial_taken = True
                rem_fraction = 0.5
                be_armed = True
                sl_price = be_lock_price

            if (
                early_cut_bars is not None
                and not partial_taken
                and (j - entry_idx + 1) >= early_cut_bars
                and (
                    (direction == 1 and closes[j] < eff_entry)
                    or (direction == -1 and closes[j] > eff_entry)
                )
            ):
                exit_idx = j
                raw_exit = closes[j]
                exit_reason = "EARLY_CUT"
                break

            if be_trigger_dist is not None and not be_armed:
                reached_be = (
                    highs[j] >= raw_entry + be_trigger_dist
                    if direction == 1
                    else lows[j] <= raw_entry - be_trigger_dist
                )
                if reached_be:
                    be_armed = True
                    sl_price = be_lock_price

        if direction == 1:
            eff_exit = raw_exit - half_cost
            pnl_per_oz = eff_exit - eff_entry
        else:
            eff_exit = raw_exit + half_cost
            pnl_per_oz = eff_entry - eff_exit

        nights_held = max(0, int(utc_days[exit_idx] - utc_days[entry_idx]))
        swap_cost_per_oz = nights_held * swap_per_oz_per_night if swap_per_oz_per_night > 0.0 else 0.0
        rem_units = rem_fraction * units
        rem_swap_usd = swap_cost_per_oz * rem_units
        rem_pnl_usd = (pnl_per_oz - swap_cost_per_oz) * rem_units

        swap_usd = partial_swap_usd + rem_swap_usd
        pnl_usd = partial_pnl_usd + rem_pnl_usd
        r_mult = pnl_usd / (units * sl_dist)
        equity = max(0.0, equity + pnl_usd)

        trades.append(
            {
                "signal_time": pd.Timestamp(times[i]),
                "entry_time": pd.Timestamp(times[entry_idx]),
                "exit_time": pd.Timestamp(times[exit_idx]),
                "side": "BUY" if direction == 1 else "SELL",
                "confidence": confidence,
                "risk_pct_used": round(effective_risk * 100.0, 4),
                "entry_price": eff_entry,
                "exit_price": eff_exit,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "atr_14": atr,
                "units_oz": units,
                "spread_usd": spread_usd,
                "nights_held": nights_held,
                "swap_usd": round(swap_usd, 2),
                "exit_reason": exit_reason,
                "pnl_usd": pnl_usd,
                "r_multiple": r_mult,
                "equity_after": equity,
            }
        )
        eq_records.append({"time": times[exit_idx], "equity": equity})
        i = exit_idx

    trades_df = pd.DataFrame(trades)
    equity_curve = pd.DataFrame(eq_records)
    summary = _compute_summary(
        trades_df=trades_df,
        equity_curve=equity_curve,
        initial_equity=initial_equity,
        final_equity=equity,
        threshold=threshold,
    )
    return BacktestResult(summary=summary, trades_df=trades_df, equity_curve=equity_curve)


def _split_fold_spaced(
    cand_bars: np.ndarray,
    t_first: int,
    embargo_bars: int,
    min_bars_back: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal train/val candidate split strictly before ``t_first - embargo_bars``."""
    lower_bar = (t_first - min_bars_back) if min_bars_back is not None else -1
    eligible_pos = np.flatnonzero((cand_bars < (t_first - embargo_bars)) & (cand_bars >= lower_bar))
    spaced_rel = _deduplicate_candidate_positions(
        cand_bars[eligible_pos], min_step=config.PHASE3_TRAIN_CANDIDATE_STEP
    )
    spaced_pos = eligible_pos[spaced_rel]
    if len(spaced_pos) < 160:
        spaced_pos = eligible_pos

    n_spaced = len(spaced_pos)
    val_count = max(80, int(n_spaced * config.VAL_FRACTION))
    if n_spaced - val_count < 80:
        val_count = max(40, n_spaced // 5)

    val_pos = spaced_pos[-val_count:]
    inner_val_first = int(cand_bars[val_pos[0]])
    tr_pos = spaced_pos[cand_bars[spaced_pos] < (inner_val_first - embargo_bars)]
    if len(tr_pos) < 40:
        raise ValueError(f"Insufficient inner-train candidates ({len(tr_pos)})")

    assert int(cand_bars[tr_pos].max()) < (t_first - embargo_bars)
    assert int(cand_bars[val_pos].max()) < (t_first - embargo_bars)
    assert int(cand_bars[tr_pos].max()) < (inner_val_first - embargo_bars)
    return tr_pos, val_pos


def _fit_bag10_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    w_va: np.ndarray,
    X_te: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (seed42_te, bag10_raw_te, bag10_temp_te)."""
    va_list, te_list = [], []
    for sd in SEEDS_10:
        p_va, p_te = _fit_predict_lgb(X_tr, y_tr, w_tr, X_va, y_va, w_va, X_te, {"random_state": sd})
        va_list.append(p_va)
        te_list.append(p_te)
    va_raw = np.vstack(va_list).mean(axis=0)
    te_raw = np.vstack(te_list).mean(axis=0)
    te_temp, _ = _temperature_calibrate(va_raw, y_va, te_raw)
    return te_list[0], te_raw, te_temp


def _fit_reg10_fold(
    X_tr: pd.DataFrame,
    r_tr: np.ndarray,
    X_va: pd.DataFrame,
    r_va: np.ndarray,
    X_te: pd.DataFrame,
) -> np.ndarray:
    """Fit 10-seed Huber LGBMRegressor predicting realized meta_r_mult."""
    if len(X_te) == 0:
        return np.empty(0, dtype=float)
    preds = []
    for sd in SEEDS_10:
        reg = lgb.LGBMRegressor(
            objective="huber",
            alpha=1.5,
            n_estimators=800,
            learning_rate=0.02,
            max_depth=3,
            num_leaves=10,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=3.0,
            reg_lambda=15.0,
            random_state=sd,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(
            X_tr,
            r_tr,
            eval_set=[(X_va, r_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        preds.append(reg.predict(X_te))
    return np.vstack(preds).mean(axis=0)


def _evaluate_probs_stream(
    name: str,
    group: str,
    oos_df: pd.DataFrame,
    oos_sides: np.ndarray,
    non_asia_mask: np.ndarray,
    oos_p_win: np.ndarray,
    fold_windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    cat_y: np.ndarray | None = None,
    cat_probs: np.ndarray | None = None,
    sp_rel: np.ndarray | None = None,
    thr_buy: float = 0.52,
    thr_sell: float = 0.52,
    sell_d1_filter: np.ndarray | None = None,
    be_trigger_atr: float | None = None,
    early_cut_bars: int | None = None,
    partial_tp_atr: float | None = None,
    base_opsi1_flat_fold_r: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a stream across Fair Flat 1% Opsi1, Prob-Sized Opsi1, All@0.50 Flat, and $100 Standard."""
    # Optional asymmetric threshold normalization around 0.52 so run_backtest handles separate buy/sell cutoffs
    p_buy_arr = oos_p_win.copy()
    p_sell_arr = oos_p_win.copy()
    if thr_buy != 0.52:
        p_buy_arr = np.where(oos_p_win >= thr_buy, np.maximum(oos_p_win, 0.5201), np.minimum(oos_p_win, 0.5199))
    if thr_sell != 0.52:
        p_sell_arr = np.where(oos_p_win >= thr_sell, np.maximum(oos_p_win, 0.5201), np.minimum(oos_p_win, 0.5199))

    def _make_probs(mask: np.ndarray | None) -> np.ndarray:
        sides = oos_sides.copy()
        if mask is not None:
            sides[~mask] = 0
        if sell_d1_filter is not None:
            sides[(sides == -1) & (~sell_d1_filter)] = 0
        probs = np.zeros((len(sides), 3), dtype=float)
        probs[sides == 1, 1] = p_buy_arr[sides == 1]
        probs[sides == -1, 2] = p_sell_arr[sides == -1]
        probs[sides == 0, 0] = 1.0
        return probs

    probs_all = _make_probs(None)
    probs_opsi1 = _make_probs(non_asia_mask)

    bt_opsi1_flat = run_managed_backtest(
        oos_df, probs_opsi1, threshold=0.52, prob_sizing=False,
        be_trigger_atr=be_trigger_atr, early_cut_bars=early_cut_bars, partial_tp_atr=partial_tp_atr,
    )
    bt_opsi1_ps = run_managed_backtest(
        oos_df, probs_opsi1, threshold=0.52, prob_sizing=True,
        be_trigger_atr=be_trigger_atr, early_cut_bars=early_cut_bars, partial_tp_atr=partial_tp_atr,
    )
    bt_all50_flat = run_managed_backtest(
        oos_df, probs_all, threshold=0.50 if (thr_buy == 0.52 and thr_sell == 0.52) else 0.52,
        prob_sizing=False, be_trigger_atr=be_trigger_atr, early_cut_bars=early_cut_bars, partial_tp_atr=partial_tp_atr,
    )
    bt_all52_ps = run_managed_backtest(
        oos_df, probs_all, threshold=0.52, prob_sizing=True,
        be_trigger_atr=be_trigger_atr, early_cut_bars=early_cut_bars, partial_tp_atr=partial_tp_atr,
    )

    std100_opsi1 = {str(yr): simulate_100_opsi1(bt_all52_ps.trades_df, start_year=yr) for yr in (2024, 2025, 2026)}
    fold_r = _fold_r_consistency(bt_opsi1_flat.trades_df, fold_windows)
    pos_folds = sum(1 for r in fold_r if r > 0.0)
    beat_folds = (
        sum(1 for a, b in zip(fold_r, base_opsi1_flat_fold_r) if a > b)
        if base_opsi1_flat_fold_r is not None
        else 0
    )

    auc_sp = float(roc_auc_score(cat_y[sp_rel], cat_probs[sp_rel])) if (cat_y is not None and cat_probs is not None and sp_rel is not None) else None
    brier = float(brier_score_loss(cat_y, cat_probs)) if (cat_y is not None and cat_probs is not None and np.all((cat_probs >= 0.0) & (cat_probs <= 1.0))) else None

    return {
        "name": name,
        "group": group,
        "auc_sp": round(auc_sp, 4) if auc_sp is not None else None,
        "brier": round(brier, 4) if brier is not None else None,
        "opsi1_flat": _summarize_bt(bt_opsi1_flat.summary),
        "opsi1_ps": _summarize_bt(bt_opsi1_ps.summary),
        "all50_flat": _summarize_bt(bt_all50_flat.summary),
        "all52_ps": _summarize_bt(bt_all52_ps.summary),
        "std100_opsi1": std100_opsi1,
        "pos_folds": pos_folds,
        "beat_folds": beat_folds,
        "fold_r": fold_r,
    }


def main() -> int:
    t_total = time.perf_counter()
    print("Loading Phase 4 dataset, primary signals, and 39 meta-features...")
    feat_df, primary_df, meta_X, meta_cols, meta_labels = _prepare_dataset()
    assert len(meta_cols) == 39

    cand_mask = (primary_df["primary_side"] != 0) & meta_labels["meta_label"].notna()
    cand_bars = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bars][meta_cols].reset_index(drop=True)
    y_cand = meta_labels["meta_label"].iloc[cand_bars].astype(int).to_numpy()
    r_cand = meta_labels["meta_r_mult"].iloc[cand_bars].astype(float).to_numpy()
    side_cand = primary_df["primary_side"].iloc[cand_bars].astype(int).to_numpy()
    time_cand = feat_df["time"].iloc[cand_bars].reset_index(drop=True)
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(feat_df)
    times = feat_df["time"]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    cur_start = times.iloc[0] + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    embargo_bars = config.EMBARGO_BARS

    # Buffers for full-OOS arrays
    streams_needed = [
        "0_phase4_seed42",
        "1_bag10_raw",
        "1_bag10_temp",
        "2a_decay_hl2y_raw",
        "2a_decay_hl2y_temp",
        "2b_decay_hl3y_raw",
        "2b_decay_hl3y_temp",
        "2c_roll3y_raw",
        "2c_roll3y_temp",
        "2d_roll4y_raw",
        "2d_roll4y_temp",
        "4b_sep_raw",
        "4b_sep_temp",
    ]
    full_probs: dict[str, np.ndarray] = {k: np.zeros(n_total, dtype=float) for k in streams_needed}
    cand_probs: dict[str, list[np.ndarray]] = {k: [] for k in streams_needed}
    reg_full = np.full(n_total, np.nan, dtype=float)
    reg_cand_list: list[np.ndarray] = []

    oos_bars_list: list[np.ndarray] = []
    oos_cand_y: list[np.ndarray] = []
    oos_cand_r: list[np.ndarray] = []
    oos_cand_bars: list[np.ndarray] = []
    fold_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    hours_per_year = 24.0 * 365.0
    bars_3y = int(round(3.0 * hours_per_year))
    bars_4y = int(round(4.0 * hours_per_year))

    fold_idx = 0
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy())
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        fold_idx += 1
        t_first, t_last = int(fold_bars[0]), int(fold_bars[-1])
        f_start_ts = pd.Timestamp(times.iloc[t_first]).tz_convert("UTC")
        f_end_ts = pd.Timestamp(times.iloc[t_last]).tz_convert("UTC")
        fold_windows.append((f_start_ts, f_end_ts))

        cand_pos = np.flatnonzero((cand_bars >= t_first) & (cand_bars <= t_last))
        fc_bars = cand_bars[cand_pos]
        X_te = X_cand.iloc[cand_pos]

        # Standard expanding split
        tr_pos, val_pos = _split_fold_spaced(cand_bars, t_first, embargo_bars)
        X_tr, y_tr, w_tr = X_cand.iloc[tr_pos], y_cand[tr_pos], weights[tr_pos]
        X_va, y_va, w_va = X_cand.iloc[val_pos], y_cand[val_pos], weights[val_pos]

        # 1. Baseline & Bag10
        p_s42, p_b10_raw, p_b10_temp = _fit_bag10_fold(X_tr, y_tr, w_tr, X_va, y_va, w_va, X_te)

        # 2. Time-decay (HL=2y, 3y) & Rolling (3y, 4y)
        t_ref = pd.Timestamp(times.iloc[t_first]).tz_convert("UTC")
        age_tr_yrs = (t_ref - time_cand.iloc[tr_pos]).dt.total_seconds().to_numpy() / (365.0 * 86400.0)
        age_va_yrs = (t_ref - time_cand.iloc[val_pos]).dt.total_seconds().to_numpy() / (365.0 * 86400.0)
        assert np.all(age_tr_yrs >= 0.0) and np.all(age_va_yrs >= 0.0)

        w_tr_hl2 = w_tr * np.power(0.5, age_tr_yrs / 2.0)
        w_va_hl2 = w_va * np.power(0.5, age_va_yrs / 2.0)
        _, p_hl2_raw, p_hl2_temp = _fit_bag10_fold(X_tr, y_tr, w_tr_hl2, X_va, y_va, w_va_hl2, X_te)

        w_tr_hl3 = w_tr * np.power(0.5, age_tr_yrs / 3.0)
        w_va_hl3 = w_va * np.power(0.5, age_va_yrs / 3.0)
        _, p_hl3_raw, p_hl3_temp = _fit_bag10_fold(X_tr, y_tr, w_tr_hl3, X_va, y_va, w_va_hl3, X_te)

        tr_r3, va_r3 = _split_fold_spaced(cand_bars, t_first, embargo_bars, min_bars_back=bars_3y)
        _, p_r3_raw, p_r3_temp = _fit_bag10_fold(
            X_cand.iloc[tr_r3], y_cand[tr_r3], weights[tr_r3],
            X_cand.iloc[va_r3], y_cand[va_r3], weights[va_r3], X_te
        )

        tr_r4, va_r4 = _split_fold_spaced(cand_bars, t_first, embargo_bars, min_bars_back=bars_4y)
        _, p_r4_raw, p_r4_temp = _fit_bag10_fold(
            X_cand.iloc[tr_r4], y_cand[tr_r4], weights[tr_r4],
            X_cand.iloc[va_r4], y_cand[va_r4], weights[va_r4], X_te
        )

        # 3. Direct E[R] Regressor
        pred_r_te = _fit_reg10_fold(X_tr, r_cand[tr_pos], X_va, r_cand[val_pos], X_te)

        # 4B. Separate BUY & SELL models
        te_sides = side_cand[cand_pos]
        p_sep_raw = np.zeros(len(cand_pos), dtype=float)
        p_sep_temp = np.zeros(len(cand_pos), dtype=float)
        for sd_val in (1, -1):
            side_mask_all = side_cand == sd_val
            tr_side = np.flatnonzero((cand_bars < (t_first - embargo_bars)) & side_mask_all)
            sp_rel_side = _deduplicate_candidate_positions(cand_bars[tr_side], min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)
            tr_side_sp = tr_side[sp_rel_side]
            if len(tr_side_sp) < 100:
                tr_side_sp = tr_side
            vc = max(50, int(len(tr_side_sp) * config.VAL_FRACTION))
            if len(tr_side_sp) - vc < 50:
                vc = max(25, len(tr_side_sp) // 5)
            va_s = tr_side_sp[-vc:]
            tr_s = tr_side_sp[cand_bars[tr_side_sp] < (int(cand_bars[va_s[0]]) - embargo_bars)]
            assert len(tr_s) >= 40, f"Fold {fold_idx} side {sd_val}: only {len(tr_s)} samples"
            assert int(cand_bars[tr_s].max()) < (int(cand_bars[va_s[0]]) - embargo_bars)

            te_side_idx = np.flatnonzero(te_sides == sd_val)
            if len(te_side_idx) > 0:
                _, pr_s, pt_s = _fit_bag10_fold(
                    X_cand.iloc[tr_s], y_cand[tr_s], weights[tr_s],
                    X_cand.iloc[va_s], y_cand[va_s], weights[va_s],
                    X_te.iloc[te_side_idx],
                )
                p_sep_raw[te_side_idx] = pr_s
                p_sep_temp[te_side_idx] = pt_s

        if len(cand_pos) > 0:
            fold_map = {
                "0_phase4_seed42": p_s42,
                "1_bag10_raw": p_b10_raw,
                "1_bag10_temp": p_b10_temp,
                "2a_decay_hl2y_raw": p_hl2_raw,
                "2a_decay_hl2y_temp": p_hl2_temp,
                "2b_decay_hl3y_raw": p_hl3_raw,
                "2b_decay_hl3y_temp": p_hl3_temp,
                "2c_roll3y_raw": p_r3_raw,
                "2c_roll3y_temp": p_r3_temp,
                "2d_roll4y_raw": p_r4_raw,
                "2d_roll4y_temp": p_r4_temp,
                "4b_sep_raw": p_sep_raw,
                "4b_sep_temp": p_sep_temp,
            }
            for k, arr in fold_map.items():
                full_probs[k][fc_bars] = arr
                cand_probs[k].append(arr)

            reg_full[fc_bars] = pred_r_te
            reg_cand_list.append(pred_r_te)
            oos_cand_y.append(y_cand[cand_pos])
            oos_cand_r.append(r_cand[cand_pos])
            oos_cand_bars.append(fc_bars)

        oos_bars_list.append(fold_bars)
        cur_start = cur_end

    print(f"Finished training Exp #1-#4 across {fold_idx} folds in {time.perf_counter() - t_total:.1f}s.")

    cat_bars = np.concatenate(oos_bars_list)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    next_hr = (oos_df["time"] + pd.Timedelta(hours=1)).dt.hour.to_numpy()
    non_asia_mask = next_hr >= 7
    aligned_d1_arr = meta_X["aligned_d1_trend"].iloc[cat_bars].to_numpy(dtype=float)
    sell_d1down_mask = aligned_d1_arr > 0.0

    cat_y = np.concatenate(oos_cand_y)
    cat_r = np.concatenate(oos_cand_r)
    cat_cbars = np.concatenate(oos_cand_bars)
    sp_rel = _deduplicate_candidate_positions(cat_cbars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)

    # Parity check between run_managed_backtest and src.backtester.run_backtest
    p0_probs = _build_probs_matrix(oos_sides, full_probs["0_phase4_seed42"][cat_bars], non_asia_mask=None)
    bt_native = run_backtest(
        oos_df, p0_probs, threshold=0.52, prob_sizing=True,
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )
    bt_managed = run_managed_backtest(oos_df, p0_probs, threshold=0.52, prob_sizing=True)
    assert abs(bt_native.summary["total_return_pct"] - bt_managed.summary["total_return_pct"]) < 1e-6, "Managed backtest parity failed!"
    assert bt_native.summary["total_trades"] == bt_managed.summary["total_trades"]
    print("Parity check PASSED: run_managed_backtest == src.backtester.run_backtest.")

    results: list[dict[str, Any]] = []

    # Anchor baseline first so we have base_fold_r
    base_res = _evaluate_probs_stream(
        "0_phase4_seed42", "Anchor", oos_df, oos_sides, non_asia_mask,
        full_probs["0_phase4_seed42"][cat_bars], fold_windows,
        cat_y=cat_y, cat_probs=np.concatenate(cand_probs["0_phase4_seed42"]), sp_rel=sp_rel,
    )
    results.append(base_res)
    base_fold_r = base_res["fold_r"]

    # Remaining Exp #1, #2, #4B streams
    stream_groups = [
        ("1_bag10_raw", "Exp1_BagCal"),
        ("1_bag10_temp", "Exp1_BagCal"),
        ("2a_decay_hl2y_raw", "Exp2_TimeDecay"),
        ("2a_decay_hl2y_temp", "Exp2_TimeDecay"),
        ("2b_decay_hl3y_raw", "Exp2_TimeDecay"),
        ("2b_decay_hl3y_temp", "Exp2_TimeDecay"),
        ("2c_roll3y_raw", "Exp2_TimeDecay"),
        ("2c_roll3y_temp", "Exp2_TimeDecay"),
        ("2d_roll4y_raw", "Exp2_TimeDecay"),
        ("2d_roll4y_temp", "Exp2_TimeDecay"),
        ("4b_sep_raw", "Exp4_Asymmetric"),
        ("4b_sep_temp", "Exp4_Asymmetric"),
    ]
    for vn, grp in stream_groups:
        results.append(
            _evaluate_probs_stream(
                vn, grp, oos_df, oos_sides, non_asia_mask,
                full_probs[vn][cat_bars], fold_windows,
                cat_y=cat_y, cat_probs=np.concatenate(cand_probs[vn]), sp_rel=sp_rel,
                base_opsi1_flat_fold_r=base_fold_r,
            )
        )

    # Exp #3: Direct E[R] Regressor
    cat_reg = np.concatenate(reg_cand_list)
    reg_corr = {
        "spearman_all": round(float(spearmanr(cat_reg, cat_r).statistic), 4),
        "pearson_all": round(float(pearsonr(cat_reg, cat_r).statistic), 4),
        "spearman_spaced": round(float(spearmanr(cat_reg[sp_rel], cat_r[sp_rel]).statistic), 4),
        "auc_vs_win_spaced": round(float(roc_auc_score(cat_y[sp_rel], cat_reg[sp_rel])), 4),
    }
    oos_reg = reg_full[cat_bars]
    for cut in REGRESSOR_THRS:
        active_p = np.where(np.isfinite(oos_reg) & (oos_reg >= cut), 0.60, 0.0)
        results.append(
            _evaluate_probs_stream(
                f"3_reg_huber>={cut:.2f}", "Exp3_Regressor", oos_df, oos_sides, non_asia_mask,
                active_p, fold_windows, base_opsi1_flat_fold_r=base_fold_r,
            )
        )

    # Exp #4A: Asymmetric rules on bag10_raw and bag10_temp
    for base_tag in ("1_bag10_raw", "1_bag10_temp"):
        short_tag = "raw" if base_tag.endswith("raw") else "tmp"
        p_stream = full_probs[base_tag][cat_bars]
        results.append(
            _evaluate_probs_stream(
                f"4a_{short_tag}_b51_s53", "Exp4_Asymmetric", oos_df, oos_sides, non_asia_mask,
                p_stream, fold_windows, thr_buy=0.51, thr_sell=0.53, base_opsi1_flat_fold_r=base_fold_r,
            )
        )
        results.append(
            _evaluate_probs_stream(
                f"4a_{short_tag}_b52_s54", "Exp4_Asymmetric", oos_df, oos_sides, non_asia_mask,
                p_stream, fold_windows, thr_buy=0.52, thr_sell=0.54, base_opsi1_flat_fold_r=base_fold_r,
            )
        )
        results.append(
            _evaluate_probs_stream(
                f"4a_{short_tag}_sD1dn", "Exp4_Asymmetric", oos_df, oos_sides, non_asia_mask,
                p_stream, fold_windows, sell_d1_filter=sell_d1down_mask, base_opsi1_flat_fold_r=base_fold_r,
            )
        )
        results.append(
            _evaluate_probs_stream(
                f"4a_{short_tag}_longOnly", "Exp4_Asymmetric", oos_df, np.where(oos_sides == 1, 1, 0), non_asia_mask,
                p_stream, fold_windows, base_opsi1_flat_fold_r=base_fold_r,
            )
        )

    # Exp #5: Non-Trailing Trade Management on 1_bag10_raw and 1_bag10_temp
    for base_tag in ("1_bag10_raw", "1_bag10_temp"):
        short_tag = "raw" if base_tag.endswith("raw") else "tmp"
        p_stream = full_probs[base_tag][cat_bars]
        for m_name, kw in [
            (f"5a_{short_tag}_be1.5", {"be_trigger_atr": 1.5}),
            (f"5b_{short_tag}_be2.25", {"be_trigger_atr": 2.25}),
            (f"5c_{short_tag}_cut12h", {"early_cut_bars": 12}),
            (f"5d_{short_tag}_cut18h", {"early_cut_bars": 18}),
            (f"5e_{short_tag}_part1.5R", {"partial_tp_atr": 2.25}),
        ]:
            results.append(
                _evaluate_probs_stream(
                    m_name, "Exp5_TradeMgmt", oos_df, oos_sides, non_asia_mask,
                    p_stream, fold_windows, base_opsi1_flat_fold_r=base_fold_r, **kw,
                )
            )

    # Print Structured Tables
    print(f"\nExp #3 Regressor OOS Correlation vs realized R: {reg_corr}")
    print("\n" + "=" * 134)
    print("FAIR APPLES-TO-APPLES BENCHMARK: OPSI 1 NON-ASIA FLAT 1% RISK + OPSI 1 PROB-SIZED + $100 STANDARD OPSI 1")
    print("=" * 134)
    hdr = (
        f"{'Variant':<22} | {'Opsi1 Flat1%: Tr  PF    Ret%   DD%   Sh   ExpR':<45} | "
        f"{'Opsi1 PS: Ret%  DD%':<19} | "
        f"{'$100 2024 / 2025 / 2026 (DD26)':<31} | {'Pos(Beat)'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        f = r["opsi1_flat"]
        ps = r["opsi1_ps"]
        s24 = r["std100_opsi1"]["2024"]
        s25 = r["std100_opsi1"]["2025"]
        s26 = r["std100_opsi1"]["2026"]
        mc = "!" if (s24["mc"] or s25["mc"] or s26["mc"]) else ""
        print(
            f"{r['name']:<22} | "
            f"{f['trades']:>3} {f['profit_factor']:>5.3f} {f['total_return_pct']:>+6.2f}% {f['max_drawdown_pct']:>5.2f}% {f['sharpe_daily']:>+5.2f} {f['expectancy_r']:>+6.3f} | "
            f"{ps['total_return_pct']:>+6.2f}% {ps['max_drawdown_pct']:>5.2f}% | "
            f"${s24['final_eq']:>6.0f}/${s25['final_eq']:>6.0f}/${s26['final_eq']:>5.0f} ({s26['max_dd']:>4.1f}%){mc:<1} | "
            f"{r['pos_folds']:>2}/{fold_idx} (+{r['beat_folds']:>2})"
        )

    # Champion Leaderboard sorted by Opsi1 Flat 1% Sharpe + PF among variants with >= 90 trades
    elig = [r for r in results if r["opsi1_flat"]["trades"] >= 90]
    champs = sorted(
        elig,
        key=lambda r: (
            r["opsi1_flat"]["sharpe_daily"],
            r["opsi1_flat"]["profit_factor"],
            r["pos_folds"],
            -r["opsi1_flat"]["max_drawdown_pct"],
        ),
        reverse=True,
    )
    print("\n" + "=" * 96)
    print("TOP 8 CHAMPIONS (>= 90 TRADES, RANKED BY FLAT-RISK OPSI 1 SHARPE & PF)")
    print("=" * 96)
    for idx, c in enumerate(champs[:8], start=1):
        f = c["opsi1_flat"]
        s24 = c["std100_opsi1"]["2024"]["final_eq"]
        s26 = c["std100_opsi1"]["2026"]["final_eq"]
        d26 = c["std100_opsi1"]["2026"]["max_dd"]
        print(
            f"  #{idx}. {c['name']:<22} | {f['trades']:>3}tr PF={f['profit_factor']:.3f} Ret={f['total_return_pct']:+.2f}% "
            f"DD={f['max_drawdown_pct']:.2f}% Sh={f['sharpe_daily']:+.2f} Exp={f['expectancy_r']:+.3f}R | "
            f"Pos={c['pos_folds']}/11 | $100: '24=${s24:,.0f} '26=${s26:,.0f} (DD {d26:.1f}%)"
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_folds": fold_idx,
        "reg_oos_correlation": reg_corr,
        "results": results,
        "top8_champions": [c["name"] for c in champs[:8]],
        "elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved JSON report to {REPORT_PATH} (total elapsed {report['elapsed_sec']}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
