"""Strictly causal local walk-forward Soft Pruning study (25-34 features).

Evaluates gentle pruning of the 39 Phase 4 meta-features across 11 expanding
walk-forward folds (leaving all production files untouched):
  - Baseline anchor: ``0_phase4_all_39`` (39 features)
  - Causal in-fold Soft Pruning (``val_shap`` & ``gain``): Top 33, 31, 29, 27, 25
  - Structural domain noise-drop ablations:
      * ``drop_time5`` (34): drop is_london, is_ny, is_overlap, hour_sin, hour_cos
      * ``drop_time5_side`` (33): drop above 5 + side
      * ``drop_time5_side_er2`` (31): drop above 6 + efficiency_ratio_24, efficiency_ratio_72
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.model import _deduplicate_candidate_positions
from scripts.train_phase4_feature_pruning import (
    _build_probs_matrix,
    _fit_fold_pilot,
    _prepare_dataset,
    _rank_features_desc,
    _run_bt,
    _summarize_bt,
    simulate_100_opsi1,
)

REPORT_PATH = config.MODELS_DIR / "phase4_soft_pruning_report.json"

TIME5_COLS = ["is_london", "is_ny", "is_overlap", "hour_sin", "hour_cos"]
TIME5_SIDE_COLS = [*TIME5_COLS, "side"]
TIME5_SIDE_ER2_COLS = [*TIME5_SIDE_COLS, "efficiency_ratio_24", "efficiency_ratio_72"]

VARIANTS: list[dict[str, Any]] = [
    {"name": "0_phase4_all_39", "kind": "all", "k": 39, "drop": []},
    {"name": "val_shap_top33", "kind": "val_shap", "k": 33, "drop": []},
    {"name": "val_shap_top31", "kind": "val_shap", "k": 31, "drop": []},
    {"name": "val_shap_top29", "kind": "val_shap", "k": 29, "drop": []},
    {"name": "val_shap_top27", "kind": "val_shap", "k": 27, "drop": []},
    {"name": "val_shap_top25", "kind": "val_shap", "k": 25, "drop": []},
    {"name": "gain_top33", "kind": "gain", "k": 33, "drop": []},
    {"name": "gain_top31", "kind": "gain", "k": 31, "drop": []},
    {"name": "gain_top29", "kind": "gain", "k": 29, "drop": []},
    {"name": "gain_top27", "kind": "gain", "k": 27, "drop": []},
    {"name": "gain_top25", "kind": "gain", "k": 25, "drop": []},
    {"name": "drop_time5", "kind": "structural", "k": 34, "drop": TIME5_COLS},
    {"name": "drop_time5_side", "kind": "structural", "k": 33, "drop": TIME5_SIDE_COLS},
    {"name": "drop_time5_side_er2", "kind": "structural", "k": 31, "drop": TIME5_SIDE_ER2_COLS},
]


def _fold_r_consistency(
    trades_df: pd.DataFrame,
    fold_windows: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[float]:
    """Sum realized R-multiple per walk-forward fold window based on trade entry_time."""
    if trades_df.empty:
        return [0.0 for _ in fold_windows]
    entry_dt = pd.to_datetime(trades_df["entry_time"], utc=True)
    r_vals = trades_df["r_multiple"].astype(float)
    out: list[float] = []
    for f_start, f_end in fold_windows:
        mask = (entry_dt >= f_start) & (entry_dt <= f_end)
        out.append(round(float(r_vals.loc[mask].sum()), 3))
    return out


def main() -> int:
    t_total = time.perf_counter()
    print("Loading Phase 4 dataset, primary signals, and 39 meta-features...")
    feat_df, primary_df, meta_X, meta_cols, meta_labels = _prepare_dataset()
    assert len(meta_cols) == 39, f"Expected 39 Phase 4 meta-features, got {len(meta_cols)}"

    for col in TIME5_SIDE_ER2_COLS:
        if col not in meta_cols:
            raise ValueError(f"Structural drop column '{col}' missing from meta_cols!")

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

    vnames = [v["name"] for v in VARIANTS]
    oos_p_win_full: dict[str, np.ndarray] = {vn: np.zeros(n_total, dtype=float) for vn in vnames}
    oos_cand_probs: dict[str, list[np.ndarray]] = {vn: [] for vn in vnames}

    oos_bars_list: list[np.ndarray] = []
    oos_cand_y: list[np.ndarray] = []
    oos_cand_bars: list[np.ndarray] = []
    fold_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    fold_records: list[dict[str, Any]] = []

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
            raise ValueError(f"Fold {fold_idx}: insufficient inner-train spaced candidates ({len(tr_pos)})")

        assert int(cand_bars[tr_pos].max()) < (t_first - embargo_bars), "Leakage into inner train!"
        assert int(cand_bars[val_pos].max()) < (t_first - embargo_bars), "Leakage into inner val!"
        assert int(cand_bars[tr_pos].max()) < (inner_val_first - embargo_bars), "Train-val embargo violated!"

        X_tr_all, y_tr, w_tr = X_cand.iloc[tr_pos], y_cand[tr_pos], weights[tr_pos]
        X_va_all, y_va, w_va = X_cand.iloc[val_pos], y_cand[val_pos], weights[val_pos]

        # 1. Fit 39-feature pilot ONCE per fold
        pilot = _fit_fold_pilot(X_tr_all, y_tr, w_tr, X_va_all, y_va, w_va)

        # 2. Strictly causal in-fold feature rankings
        gain_scores = np.asarray(pilot.booster_.feature_importance(importance_type="gain"), dtype=float)
        contrib = np.asarray(pilot.booster_.predict(X_va_all, pred_contrib=True), dtype=float)
        shap_scores = np.mean(np.abs(contrib[:, : len(meta_cols)]), axis=0)

        gain_order = _rank_features_desc(meta_cols, gain_scores)
        shap_order = _rank_features_desc(meta_cols, shap_scores)

        cand_pos = np.flatnonzero((cand_bars >= t_first) & (cand_bars <= t_last))
        fc_bars = cand_bars[cand_pos]
        X_te_all = X_cand.iloc[cand_pos]

        # 3. Fit and predict each variant
        for spec in VARIANTS:
            vn = spec["name"]
            kind = spec["kind"]
            k = int(spec["k"])
            if kind == "all":
                clf = pilot
                sel_cols = meta_cols
            else:
                if kind == "val_shap":
                    sel_cols = shap_order[:k]
                elif kind == "gain":
                    sel_cols = gain_order[:k]
                elif kind == "structural":
                    drop_set = set(spec["drop"])
                    sel_cols = [c for c in meta_cols if c not in drop_set]
                else:
                    raise ValueError(f"Unknown variant kind: {kind}")
                assert len(sel_cols) == k, f"{vn}: expected {k} cols, got {len(sel_cols)}"
                clf = _fit_fold_pilot(X_tr_all[sel_cols], y_tr, w_tr, X_va_all[sel_cols], y_va, w_va)

            if len(cand_pos) > 0:
                p_win = np.clip(clf.predict_proba(X_te_all[sel_cols])[:, 1], 1e-6, 1.0 - 1e-6)
                oos_p_win_full[vn][fc_bars] = p_win
                oos_cand_probs[vn].append(p_win)

        if len(cand_pos) > 0:
            oos_cand_y.append(y_cand[cand_pos])
            oos_cand_bars.append(fc_bars)
        oos_bars_list.append(fold_bars)

        fold_records.append(
            {
                "fold": fold_idx,
                "start": str(f_start_ts),
                "end": str(f_end_ts),
                "n_train": int(len(tr_pos)),
                "n_val": int(len(val_pos)),
                "n_test_cand": int(len(cand_pos)),
                "gain_dropped_bottom6": gain_order[33:],
                "shap_dropped_bottom6": shap_order[33:],
            }
        )
        cur_start = cur_end

    print(f"Completed {fold_idx} walk-forward folds across {len(VARIANTS)} variants in {time.perf_counter() - t_total:.1f}s.")
    print("Running OOS backtests, per-fold consistency & $100 Standard Opsi 1 simulations...")

    cat_bars = np.concatenate(oos_bars_list)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    next_hr = (oos_df["time"] + pd.Timedelta(hours=1)).dt.hour.to_numpy()
    non_asia_mask = next_hr >= 7

    cat_y = np.concatenate(oos_cand_y)
    cat_cbars = np.concatenate(oos_cand_bars)
    sp_rel = _deduplicate_candidate_positions(cat_cbars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)

    variant_results: list[dict[str, Any]] = []
    baseline_opsi1_fold_r: list[float] | None = None
    baseline_all52_fold_r: list[float] | None = None

    for spec in VARIANTS:
        vn = spec["name"]
        k = int(spec["k"])
        cat_probs = np.concatenate(oos_cand_probs[vn])
        roc_all = float(roc_auc_score(cat_y, cat_probs))
        roc_sp = float(roc_auc_score(cat_y[sp_rel], cat_probs[sp_rel]))
        brier = float(brier_score_loss(cat_y, cat_probs))

        oos_p_win = oos_p_win_full[vn][cat_bars]
        probs_all = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=None)
        probs_opsi1 = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=non_asia_mask)

        bt_50 = _run_bt(oos_df, probs_all, threshold=0.50)
        bt_52 = _run_bt(oos_df, probs_all, threshold=0.52)
        bt_opsi1_52 = _run_bt(oos_df, probs_opsi1, threshold=0.52)

        std100_opsi1 = {str(yr): simulate_100_opsi1(bt_52.trades_df, start_year=yr) for yr in (2024, 2025, 2026)}

        all52_fold_r = _fold_r_consistency(bt_52.trades_df, fold_windows)
        opsi1_fold_r = _fold_r_consistency(bt_opsi1_52.trades_df, fold_windows)

        if vn == "0_phase4_all_39":
            baseline_all52_fold_r = all52_fold_r
            baseline_opsi1_fold_r = opsi1_fold_r

        pos_all52 = sum(1 for r in all52_fold_r if r > 0.0)
        pos_opsi1 = sum(1 for r in opsi1_fold_r if r > 0.0)
        beat_all52 = (
            sum(1 for a, b in zip(all52_fold_r, baseline_all52_fold_r) if a > b)
            if baseline_all52_fold_r is not None
            else 0
        )
        beat_opsi1 = (
            sum(1 for a, b in zip(opsi1_fold_r, baseline_opsi1_fold_r) if a > b)
            if baseline_opsi1_fold_r is not None
            else 0
        )

        variant_results.append(
            {
                "variant": vn,
                "kind": spec["kind"],
                "n_features": k,
                "roc_auc_all": round(roc_all, 4),
                "roc_auc_spaced": round(roc_sp, 4),
                "brier": round(brier, 4),
                "all_050": _summarize_bt(bt_50.summary),
                "all_052": _summarize_bt(bt_52.summary),
                "opsi1_052": _summarize_bt(bt_opsi1_52.summary),
                "std100_opsi1": std100_opsi1,
                "fold_consistency": {
                    "all_052_pos_folds": pos_all52,
                    "all_052_beat_base": beat_all52,
                    "all_052_fold_r": all52_fold_r,
                    "opsi1_052_pos_folds": pos_opsi1,
                    "opsi1_052_beat_base": beat_opsi1,
                    "opsi1_052_fold_r": opsi1_fold_r,
                },
            }
        )

    # Print formatted tables
    print("\n" + "=" * 124)
    print("SOFT PRUNING BENCHMARK (25-34 FEATURES vs PHASE 4 39 FEATURES)")
    print("=" * 124)
    header = (
        f"{'Variant':<20} | {'K':>2} | {'AUC(sp)':>7} | "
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
            f"{r['variant']:<20} | {r['n_features']:>2} | {r['roc_auc_spaced']:>7.4f} | "
            f"{a50['trades']:>3} {a50['profit_factor']:>5.3f} {a50['total_return_pct']:>+7.2f}% {a50['max_drawdown_pct']:>5.2f}% {a50['sharpe_daily']:>+5.2f} | "
            f"{a52['trades']:>3} {a52['profit_factor']:>5.3f} {a52['total_return_pct']:>+7.2f}% {a52['max_drawdown_pct']:>5.2f}% {a52['sharpe_daily']:>+5.2f} | "
            f"{o52['trades']:>3} {o52['profit_factor']:>5.3f} {o52['total_return_pct']:>+6.2f}% {o52['max_drawdown_pct']:>5.2f}%"
        )

    print("\n" + "=" * 114)
    print("$100 STANDARD OPSI 1 + PER-FOLD CONSISTENCY (11 FOLDS)")
    print("=" * 114)
    h2 = (
        f"{'Variant':<20} | {'2024->Now (Final / Min / DD / Tr)':<34} | "
        f"{'2025->Now (Final / DD)':<22} | "
        f"{'2026->Now (Final / Min / DD)':<28} | "
        f"{'Opsi1 Pos/Beat'}"
    )
    print(h2)
    print("-" * len(h2))
    for r in variant_results:
        s24 = r["std100_opsi1"]["2024"]
        s25 = r["std100_opsi1"]["2025"]
        s26 = r["std100_opsi1"]["2026"]
        fc = r["fold_consistency"]
        mc_flag = "!" if (s24["mc"] or s25["mc"] or s26["mc"]) else ""
        print(
            f"{r['variant']:<20} | "
            f"${s24['final_eq']:>8.2f} / ${s24['min_eq']:>5.1f} / {s24['max_dd']:>4.1f}% / {s24['tr']:>3}tr | "
            f"${s25['final_eq']:>8.2f} / {s25['max_dd']:>4.1f}% | "
            f"${s26['final_eq']:>7.2f} / ${s26['min_eq']:>5.1f} / {s26['max_dd']:>4.1f}%{mc_flag:<1} | "
            f"{fc['opsi1_052_pos_folds']:>2}/{fold_idx} (+{fc['opsi1_052_beat_base']:>2})"
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_folds": fold_idx,
        "oos_period": {"start": str(oos_df["time"].iloc[0]), "end": str(oos_df["time"].iloc[-1])},
        "variants": variant_results,
        "folds": fold_records,
        "elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved JSON report to {REPORT_PATH} (total elapsed {report['elapsed_sec']}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
