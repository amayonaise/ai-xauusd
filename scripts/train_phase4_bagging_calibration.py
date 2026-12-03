"""Experiment #1: Multi-Seed Bagging + Diversified LightGBM + Strictly Causal Calibration.

Evaluates whether averaging multiple LightGBM seeds / slightly diversified
architectures and applying strictly causal inner-val calibration (Platt or
Temperature Scaling) reduces threshold variance and improves OOS consistency
over the single-seed Phase 4 baseline (``seed=42``).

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

try:
    from scipy.optimize import minimize_scalar
except ImportError:  # pragma: no cover - clean grid fallback
    minimize_scalar = None

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.model import _deduplicate_candidate_positions, _make_phase3_lgbm_classifier
from scripts.train_phase4_feature_pruning import (
    _build_probs_matrix,
    _prepare_dataset,
    _run_bt,
    _summarize_bt,
    simulate_100_opsi1,
)
from scripts.train_phase4_soft_pruning import _fold_r_consistency

REPORT_PATH = config.MODELS_DIR / "phase4_bagging_calibration_report.json"

SEEDS_20: list[int] = [
    42, 101, 202, 303, 404, 505, 606, 707, 808, 909,
    1010, 1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919,
]

DIVERSE_SPECS: list[dict[str, Any]] = [
    {"random_state": 2121, "max_depth": 3, "num_leaves": 8,  "colsample_bytree": 0.6, "subsample": 0.75, "reg_lambda": 15.0, "min_child_samples": 50},
    {"random_state": 2222, "max_depth": 3, "num_leaves": 10, "colsample_bytree": 0.7, "subsample": 0.80, "reg_lambda": 10.0, "min_child_samples": 40},
    {"random_state": 2323, "max_depth": 3, "num_leaves": 12, "colsample_bytree": 0.8, "subsample": 0.85, "reg_lambda": 22.0, "min_child_samples": 65},
    {"random_state": 2424, "max_depth": 4, "num_leaves": 10, "colsample_bytree": 0.6, "subsample": 0.85, "reg_lambda": 22.0, "min_child_samples": 65},
    {"random_state": 2525, "max_depth": 4, "num_leaves": 12, "colsample_bytree": 0.7, "subsample": 0.75, "reg_lambda": 15.0, "min_child_samples": 50},
    {"random_state": 2626, "max_depth": 3, "num_leaves": 8,  "colsample_bytree": 0.8, "subsample": 0.80, "reg_lambda": 10.0, "min_child_samples": 40},
    {"random_state": 2727, "max_depth": 4, "num_leaves": 8,  "colsample_bytree": 0.7, "subsample": 0.85, "reg_lambda": 15.0, "min_child_samples": 40},
    {"random_state": 2828, "max_depth": 3, "num_leaves": 10, "colsample_bytree": 0.6, "subsample": 0.80, "reg_lambda": 22.0, "min_child_samples": 50},
    {"random_state": 2929, "max_depth": 4, "num_leaves": 12, "colsample_bytree": 0.8, "subsample": 0.75, "reg_lambda": 10.0, "min_child_samples": 65},
    {"random_state": 3030, "max_depth": 3, "num_leaves": 12, "colsample_bytree": 0.7, "subsample": 0.80, "reg_lambda": 15.0, "min_child_samples": 65},
]

ENSEMBLE_VARIANTS: list[str] = [
    "0_phase4_seed42",
    "bag_5seeds",
    "bag_10seeds",
    "bag_20seeds",
    "bag_10_logit",
    "bag_10_diverse",
    "bag_20_plus_div10",
    "bag_10_platt",
    "bag_10_platt_w",
    "bag_10_temp",
    "bag_10_div_temp",
]

SWEEP_VARIANTS: list[str] = [
    "0_phase4_seed42",
    "bag_10seeds",
    "bag_20seeds",
    "bag_10_diverse",
    "bag_10_temp",
]
SWEEP_THRS: list[float] = [0.48, 0.50, 0.51, 0.52, 0.53, 0.54]


def _clip_p(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _fit_predict_lgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    w_va: np.ndarray,
    X_te: pd.DataFrame,
    params_override: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    clf = _make_phase3_lgbm_classifier()
    clf.set_params(**params_override)
    clf.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        eval_X=X_va,
        eval_y=y_va,
        eval_sample_weight=[w_va],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    p_va = _clip_p(clf.predict_proba(X_va)[:, 1])
    p_te = _clip_p(clf.predict_proba(X_te)[:, 1]) if len(X_te) > 0 else np.empty(0, dtype=float)
    return p_va, p_te


def _platt_calibrate(
    p_va: np.ndarray,
    y_va: np.ndarray,
    p_te: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    if len(p_te) == 0 or len(np.unique(y_va)) < 2:
        return p_te
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    lr.fit(_logit(p_va).reshape(-1, 1), y_va, sample_weight=sample_weight)
    return _clip_p(lr.predict_proba(_logit(p_te).reshape(-1, 1))[:, 1])


def _temperature_calibrate(
    p_va: np.ndarray,
    y_va: np.ndarray,
    p_te: np.ndarray,
) -> tuple[np.ndarray, float]:
    if len(p_te) == 0 or len(np.unique(y_va)) < 2:
        return p_te, 1.0
    z_va = _logit(p_va)

    def _loss(temp: float) -> float:
        probs = _clip_p(_sigmoid(z_va / temp))
        return float(log_loss(y_va, probs, labels=[0, 1]))

    if minimize_scalar is not None:
        res = minimize_scalar(_loss, bounds=(0.25, 4.0), method="bounded")
        best_t = float(res.x)
    else:  # pragma: no cover
        grid = np.linspace(0.25, 4.0, 151)
        best_t = float(min(grid, key=_loss))

    return _clip_p(_sigmoid(_logit(p_te) / best_t)), best_t


def _rank_desc(values: list[float], target_idx: int) -> int:
    target_val = values[target_idx]
    return 1 + sum(1 for v in values if v > target_val)


def _stats_row(values: list[float], seed42_val: float) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    return {
        "min": round(float(arr.min()), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(arr.mean()), 3),
        "max": round(float(arr.max()), 3),
        "std": round(float(arr.std(ddof=1)), 3),
        "seed42": round(float(seed42_val), 3),
        "seed42_rank": _rank_desc(values, 0),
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
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(feat_df)
    times = feat_df["time"]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    cur_start = times.iloc[0] + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    embargo_bars = config.EMBARGO_BARS

    ens_full: dict[str, np.ndarray] = {vn: np.zeros(n_total, dtype=float) for vn in ENSEMBLE_VARIANTS}
    ens_cand: dict[str, list[np.ndarray]] = {vn: [] for vn in ENSEMBLE_VARIANTS}
    seed_full: dict[int, np.ndarray] = {sd: np.zeros(n_total, dtype=float) for sd in SEEDS_20}
    seed_cand: dict[int, list[np.ndarray]] = {sd: [] for sd in SEEDS_20}

    oos_bars_list: list[np.ndarray] = []
    oos_cand_y: list[np.ndarray] = []
    oos_cand_bars: list[np.ndarray] = []
    fold_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    fold_temps: list[dict[str, Any]] = []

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

        eligible_pos = np.flatnonzero(cand_bars < (t_first - embargo_bars))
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
        if len(tr_pos) < 80:
            raise ValueError(f"Fold {fold_idx}: insufficient inner-train candidates ({len(tr_pos)})")

        assert int(cand_bars[tr_pos].max()) < (t_first - embargo_bars), "Leakage into train!"
        assert int(cand_bars[val_pos].max()) < (t_first - embargo_bars), "Leakage into inner val!"
        assert int(cand_bars[tr_pos].max()) < (inner_val_first - embargo_bars), "Train-val embargo violated!"

        X_tr, y_tr, w_tr = X_cand.iloc[tr_pos], y_cand[tr_pos], weights[tr_pos]
        X_va, y_va, w_va = X_cand.iloc[val_pos], y_cand[val_pos], weights[val_pos]

        cand_pos = np.flatnonzero((cand_bars >= t_first) & (cand_bars <= t_last))
        fc_bars = cand_bars[cand_pos]
        X_te = X_cand.iloc[cand_pos]

        va_std, te_std = [], []
        for sd in SEEDS_20:
            p_va, p_te = _fit_predict_lgb(X_tr, y_tr, w_tr, X_va, y_va, w_va, X_te, {"random_state": sd})
            va_std.append(p_va)
            te_std.append(p_te)
            if len(cand_pos) > 0:
                seed_full[sd][fc_bars] = p_te
                seed_cand[sd].append(p_te)

        va_div, te_div = [], []
        for spec in DIVERSE_SPECS:
            p_va, p_te = _fit_predict_lgb(X_tr, y_tr, w_tr, X_va, y_va, w_va, X_te, spec)
            va_div.append(p_va)
            te_div.append(p_te)

        if len(cand_pos) > 0:
            te_std_arr = np.vstack(te_std)  # (20, n_te)
            va_std_arr = np.vstack(va_std)  # (20, n_va)
            te_div_arr = np.vstack(te_div)  # (10, n_te)
            va_div_arr = np.vstack(va_div)  # (10, n_va)

            p_va_10 = va_std_arr[:10].mean(axis=0)
            p_te_10 = te_std_arr[:10].mean(axis=0)
            p_va_div = va_div_arr.mean(axis=0)
            p_te_div = te_div_arr.mean(axis=0)

            p_te_10_temp, t_bag10 = _temperature_calibrate(p_va_10, y_va, p_te_10)
            p_te_div_temp, t_div = _temperature_calibrate(p_va_div, y_va, p_te_div)

            fold_preds: dict[str, np.ndarray] = {
                "0_phase4_seed42": te_std_arr[0],
                "bag_5seeds": te_std_arr[:5].mean(axis=0),
                "bag_10seeds": p_te_10,
                "bag_20seeds": te_std_arr.mean(axis=0),
                "bag_10_logit": _clip_p(_sigmoid(_logit(te_std_arr[:10]).mean(axis=0))),
                "bag_10_diverse": p_te_div,
                "bag_20_plus_div10": np.vstack([te_std_arr, te_div_arr]).mean(axis=0),
                "bag_10_platt": _platt_calibrate(p_va_10, y_va, p_te_10, sample_weight=None),
                "bag_10_platt_w": _platt_calibrate(p_va_10, y_va, p_te_10, sample_weight=w_va),
                "bag_10_temp": p_te_10_temp,
                "bag_10_div_temp": p_te_div_temp,
            }
            for vn, p_arr in fold_preds.items():
                ens_full[vn][fc_bars] = p_arr
                ens_cand[vn].append(p_arr)

            fold_temps.append({"fold": fold_idx, "T_bag10": round(t_bag10, 3), "T_div10": round(t_div, 3)})
            oos_cand_y.append(y_cand[cand_pos])
            oos_cand_bars.append(fc_bars)

        oos_bars_list.append(fold_bars)
        cur_start = cur_end

    print(f"Fitted 30 LightGBM models x {fold_idx} folds ({30 * fold_idx} fits) in {time.perf_counter() - t_total:.1f}s.")
    print("Running OOS backtests, 20-seed variance diagnostics & threshold smoothness sweep...")

    cat_bars = np.concatenate(oos_bars_list)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    next_hr = (oos_df["time"] + pd.Timedelta(hours=1)).dt.hour.to_numpy()
    non_asia_mask = next_hr >= 7

    cat_y = np.concatenate(oos_cand_y)
    cat_cbars = np.concatenate(oos_cand_bars)
    sp_rel = _deduplicate_candidate_positions(cat_cbars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)

    # 1. Main Bagging & Calibration Benchmark
    variant_results: list[dict[str, Any]] = []
    base_all52_fold_r: list[float] | None = None
    base_opsi1_fold_r: list[float] | None = None

    for vn in ENSEMBLE_VARIANTS:
        cat_probs = np.concatenate(ens_cand[vn])
        roc_all = float(roc_auc_score(cat_y, cat_probs))
        roc_sp = float(roc_auc_score(cat_y[sp_rel], cat_probs[sp_rel]))
        brier = float(brier_score_loss(cat_y, cat_probs))

        oos_p_win = ens_full[vn][cat_bars]
        probs_all = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=None)
        probs_opsi1 = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=non_asia_mask)

        bt_50 = _run_bt(oos_df, probs_all, threshold=0.50)
        bt_52 = _run_bt(oos_df, probs_all, threshold=0.52)
        bt_opsi1_52 = _run_bt(oos_df, probs_opsi1, threshold=0.52)

        std100_opsi1 = {str(yr): simulate_100_opsi1(bt_52.trades_df, start_year=yr) for yr in (2024, 2025, 2026)}
        all52_fold_r = _fold_r_consistency(bt_52.trades_df, fold_windows)
        opsi1_fold_r = _fold_r_consistency(bt_opsi1_52.trades_df, fold_windows)

        if vn == "0_phase4_seed42":
            base_all52_fold_r = all52_fold_r
            base_opsi1_fold_r = opsi1_fold_r

        pos_opsi1 = sum(1 for r in opsi1_fold_r if r > 0.0)
        beat_opsi1 = (
            sum(1 for a, b in zip(opsi1_fold_r, base_opsi1_fold_r) if a > b)
            if base_opsi1_fold_r is not None
            else 0
        )

        variant_results.append(
            {
                "variant": vn,
                "roc_auc_all": round(roc_all, 4),
                "roc_auc_spaced": round(roc_sp, 4),
                "brier": round(brier, 4),
                "all_050": _summarize_bt(bt_50.summary),
                "all_052": _summarize_bt(bt_52.summary),
                "opsi1_052": _summarize_bt(bt_opsi1_52.summary),
                "std100_opsi1": std100_opsi1,
                "fold_consistency": {
                    "all_052_pos_folds": sum(1 for r in all52_fold_r if r > 0.0),
                    "opsi1_052_pos_folds": pos_opsi1,
                    "opsi1_052_beat_base": beat_opsi1,
                },
            }
        )

    # 2. Single-Seed Variance Diagnostics (20 individual seeds)
    seed_rows: list[dict[str, Any]] = []
    for sd in SEEDS_20:
        cat_probs = np.concatenate(seed_cand[sd])
        roc_sp = float(roc_auc_score(cat_y[sp_rel], cat_probs[sp_rel]))
        oos_p_win = seed_full[sd][cat_bars]
        probs_all = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=None)
        probs_opsi1 = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=non_asia_mask)

        bt_50 = _run_bt(oos_df, probs_all, threshold=0.50)
        bt_52 = _run_bt(oos_df, probs_all, threshold=0.52)
        bt_opsi1_52 = _run_bt(oos_df, probs_opsi1, threshold=0.52)
        s24 = simulate_100_opsi1(bt_52.trades_df, start_year=2024)
        s25 = simulate_100_opsi1(bt_52.trades_df, start_year=2025)
        s26 = simulate_100_opsi1(bt_52.trades_df, start_year=2026)

        seed_rows.append(
            {
                "seed": sd,
                "auc_sp": round(roc_sp, 4),
                "all50_pf": float(bt_50.summary["profit_factor"]),
                "all52_pf": float(bt_52.summary["profit_factor"]),
                "all52_tr": int(bt_52.summary["total_trades"]),
                "opsi1_pf": float(bt_opsi1_52.summary["profit_factor"]),
                "opsi1_ret": float(bt_opsi1_52.summary["total_return_pct"]),
                "opsi1_dd": float(bt_opsi1_52.summary["max_drawdown_pct"]),
                "eq100_2024": float(s24["final_eq"]),
                "eq100_2025": float(s25["final_eq"]),
                "eq100_2026": float(s26["final_eq"]),
            }
        )

    variance_summary = {
        "auc_sp": _stats_row([r["auc_sp"] for r in seed_rows], seed_rows[0]["auc_sp"]),
        "all50_pf": _stats_row([r["all50_pf"] for r in seed_rows], seed_rows[0]["all50_pf"]),
        "all52_pf": _stats_row([r["all52_pf"] for r in seed_rows], seed_rows[0]["all52_pf"]),
        "opsi1_pf": _stats_row([r["opsi1_pf"] for r in seed_rows], seed_rows[0]["opsi1_pf"]),
        "opsi1_ret": _stats_row([r["opsi1_ret"] for r in seed_rows], seed_rows[0]["opsi1_ret"]),
        "eq100_2024": _stats_row([r["eq100_2024"] for r in seed_rows], seed_rows[0]["eq100_2024"]),
        "eq100_2025": _stats_row([r["eq100_2025"] for r in seed_rows], seed_rows[0]["eq100_2025"]),
        "eq100_2026": _stats_row([r["eq100_2026"] for r in seed_rows], seed_rows[0]["eq100_2026"]),
    }

    # 3. Threshold Smoothness Sweep (Opsi1)
    sweep_results: dict[str, list[dict[str, Any]]] = {}
    for vn in SWEEP_VARIANTS:
        oos_p_win = ens_full[vn][cat_bars]
        probs_opsi1 = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=non_asia_mask)
        rows_thr = []
        for thr in SWEEP_THRS:
            bt = _run_bt(oos_df, probs_opsi1, threshold=thr)
            s = _summarize_bt(bt.summary)
            s["thr"] = thr
            rows_thr.append(s)
        sweep_results[vn] = rows_thr

    # Print Tables
    print("\n" + "=" * 96)
    print("DIAGNOSTIC 1: 20 SINGLE-SEED VARIANCE vs SEED=42 (WHERE DOES SEED=42 RANK?)")
    print("=" * 96)
    print(f"{'Metric':<14} | {'Min':>9} | {'Median':>9} | {'Mean':>9} | {'Max':>9} | {'Std':>8} | {'Seed42 (Rank/20)'}")
    print("-" * 96)
    for k, st in variance_summary.items():
        print(
            f"{k:<14} | {st['min']:>9.3f} | {st['median']:>9.3f} | {st['mean']:>9.3f} | "
            f"{st['max']:>9.3f} | {st['std']:>8.3f} | {st['seed42']:>9.3f} (#{st['seed42_rank']}/20)"
        )

    print("\n" + "=" * 124)
    print("EXPERIMENT #1: MULTI-SEED BAGGING & CALIBRATION vs PHASE 4 SEED=42")
    print("=" * 124)
    header = (
        f"{'Variant':<18} | {'AUC(sp)':>7} {'Brier':>6} | "
        f"{'All@0.50: Tr  PF     Ret%    DD%   Sh':<37} | "
        f"{'All@0.52: Tr  PF     Ret%    DD%   Sh':<37} | "
        f"{'Opsi1@0.52: Tr  PF    Ret%   DD%'}"
    )
    print(header)
    print("-" * len(header))
    for r in variant_results:
        a50 = r["all_050"]
        a52 = r["all_052"]
        o52 = r["opsi1_052"]
        print(
            f"{r['variant']:<18} | {r['roc_auc_spaced']:>7.4f} {r['brier']:>6.4f} | "
            f"{a50['trades']:>3} {a50['profit_factor']:>5.3f} {a50['total_return_pct']:>+7.2f}% {a50['max_drawdown_pct']:>5.2f}% {a50['sharpe_daily']:>+5.2f} | "
            f"{a52['trades']:>3} {a52['profit_factor']:>5.3f} {a52['total_return_pct']:>+7.2f}% {a52['max_drawdown_pct']:>5.2f}% {a52['sharpe_daily']:>+5.2f} | "
            f"{o52['trades']:>3} {o52['profit_factor']:>5.3f} {o52['total_return_pct']:>+6.2f}% {o52['max_drawdown_pct']:>5.2f}%"
        )

    print("\n" + "=" * 112)
    print("$100 STANDARD OPSI 1 + PER-FOLD CONSISTENCY (11 FOLDS)")
    print("=" * 112)
    h2 = (
        f"{'Variant':<18} | {'2024->Now (Final / Min / DD / Tr)':<34} | "
        f"{'2025->Now (Final / DD)':<22} | "
        f"{'2026->Now (Final / Min / DD)':<28} | {'Pos/Beat'}"
    )
    print(h2)
    print("-" * len(h2))
    for r in variant_results:
        s24 = r["std100_opsi1"]["2024"]
        s25 = r["std100_opsi1"]["2025"]
        s26 = r["std100_opsi1"]["2026"]
        fc = r["fold_consistency"]
        mc = "!" if (s24["mc"] or s25["mc"] or s26["mc"]) else ""
        print(
            f"{r['variant']:<18} | "
            f"${s24['final_eq']:>8.2f} / ${s24['min_eq']:>5.1f} / {s24['max_dd']:>4.1f}% / {s24['tr']:>3}tr | "
            f"${s25['final_eq']:>8.2f} / {s25['max_dd']:>4.1f}% | "
            f"${s26['final_eq']:>7.2f} / ${s26['min_eq']:>5.1f} / {s26['max_dd']:>4.1f}%{mc:<1} | "
            f"{fc['opsi1_052_pos_folds']:>2}/{fold_idx} (+{fc['opsi1_052_beat_base']:>2})"
        )

    print("\n" + "=" * 108)
    print("THRESHOLD SMOOTHNESS SWEEP (OPSI 1 NON-ASIA 07-23 UTC)")
    print("=" * 108)
    for thr in SWEEP_THRS:
        parts = []
        for vn in SWEEP_VARIANTS:
            row = next(x for x in sweep_results[vn] if x["thr"] == thr)
            parts.append(f"{vn}:{row['trades']:>3}tr PF={row['profit_factor']:.2f} {row['total_return_pct']:+.1f}%")
        print(f"thr={thr:.2f} | " + " | ".join(parts))

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_folds": fold_idx,
        "oos_period": {"start": str(oos_df["time"].iloc[0]), "end": str(oos_df["time"].iloc[-1])},
        "variance_summary_20seeds": variance_summary,
        "single_seeds": seed_rows,
        "variants": variant_results,
        "threshold_sweep_opsi1": sweep_results,
        "fold_temperatures": fold_temps,
        "elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved JSON report to {REPORT_PATH} (total elapsed {report['elapsed_sec']}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
