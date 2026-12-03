"""Walk-forward ablation comparing Phase 3.5 baseline vs Non-Asia Filter & Breakeven Stop variants."""

from __future__ import annotations

import json
import sys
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
from src.backtester import run_backtest
from src.data_loader import load_raw_data
from src.features import build_features
from src.labeling import create_meta_labels
from src.model import _deduplicate_candidate_positions, _fit_pure_lgbm_meta_model
from src.primary_strategy import build_ema_meta_features, generate_ema_adx_signals


def _eval_variant(
    name: str,
    feat_df: pd.DataFrame,
    base_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    exclude_asia: bool,
    be_trigger_atr: float | None,
) -> dict[str, Any]:
    primary_df = base_primary_df.copy()
    if exclude_asia:
        next_entry_hour = (feat_df["time"] + pd.Timedelta(hours=1)).dt.hour
        asia_entry_mask = next_entry_hour < 7
        primary_df.loc[asia_entry_mask, "primary_side"] = 0

    meta_labels_df = create_meta_labels(
        feat_df,
        primary_df["primary_side"],
        horizon=config.HORIZON_BARS,
        tp_mult=config.TP_ATR_MULT,
        sl_mult=config.SL_ATR_MULT,
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
        be_trigger_atr=be_trigger_atr,
    )

    cand_mask = (primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()

    n_total = len(feat_df)
    times = feat_df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)

    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(
            ((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy()
        )
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero(
            (cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx)
        )

        pure_model = _fit_pure_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
        )

        if len(cand_pos) > 0:
            p_win = pure_model.predict_proba_win(X_cand.iloc[cand_pos])
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)

        oos_bar_indices.append(fold_bars)
        cur_start = cur_end

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_oos_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP
    )
    roc_auc_all = (
        float(roc_auc_score(cat_cand_y, cat_cand_probs))
        if len(np.unique(cat_cand_y)) == 2
        else 0.5
    )
    roc_auc_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))

    n_oos = len(oos_df)
    unfilt_probs = np.zeros((n_oos, 3), dtype=float)
    unfilt_probs[oos_sides == 1, 1] = 1.0
    unfilt_probs[oos_sides == -1, 2] = 1.0
    unfilt_probs[oos_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_sides == 1, 1] = oos_p_win[oos_sides == 1]
    meta_probs[oos_sides == -1, 2] = oos_p_win[oos_sides == -1]
    meta_probs[oos_sides == 0, 0] = 1.0

    bt_kwargs = {
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
        "be_trigger_atr": be_trigger_atr,
    }

    unfilt_bt = run_backtest(oos_df, unfilt_probs, threshold=0.50, prob_sizing=False, **bt_kwargs)

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in config.PHASE35_THRESHOLD_CANDIDATES:
        bt_fix = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_scaled_by_thr[thr] = bt_scl

    eligible_fixed = [
        s for s in fixed_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_fixed_summary = max(
        eligible_fixed if eligible_fixed else fixed_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_fixed_summary["threshold"])
    scaled_same_bt = bt_scaled_by_thr[best_thr]

    eligible_scaled = [
        s for s in scaled_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_scaled_summary = max(
        eligible_scaled if eligible_scaled else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )

    be_exits = (
        int((scaled_same_bt.trades_df["exit_reason"] == "BE").sum())
        if not scaled_same_bt.trades_df.empty
        else 0
    )

    return {
        "name": name,
        "exclude_asia": exclude_asia,
        "be_trigger_atr": be_trigger_atr,
        "total_candidates": int(len(cand_bar_indices)),
        "oos_candidates": int(len(cat_cand_y)),
        "oos_base_win_rate": round(float(cat_cand_y.mean()), 4),
        "roc_auc_all": round(roc_auc_all, 4),
        "roc_auc_spaced": round(roc_auc_spaced, 4),
        "brier": round(brier, 4),
        "selected_thr": best_thr,
        "be_exits": be_exits,
        "unfiltered": unfilt_bt.summary,
        "selected_fixed": best_fixed_summary,
        "selected_scaled": scaled_same_bt.summary,
        "best_scaled": best_scaled_summary,
        "scaled_sweep": scaled_sweep,
    }


def main() -> int:
    print("Loading raw Parquet datasets...")
    datasets = load_raw_data()
    xau_h1 = datasets[f"{config.PRIMARY_SYMBOL}_H1"]
    xau_h4 = datasets[f"{config.PRIMARY_SYMBOL}_H4"]
    xau_d1 = datasets[f"{config.PRIMARY_SYMBOL}_D1"]
    intermarket_h1 = {sym: datasets[f"{sym}_H1"] for sym in config.INTERMARKET_SYMBOLS}

    print("Building causal features + Phase 3.5 meta-matrix...")
    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket_h1, drop_na=True)
    ema_primary_df = generate_ema_adx_signals(feat_df)
    meta_X, meta_feature_cols = build_ema_meta_features(feat_df, ema_primary_df)

    valid_meta = meta_X[meta_feature_cols].notna().all(axis=1)
    feat_df = feat_df.loc[valid_meta].reset_index(drop=True)
    ema_primary_df = ema_primary_df.loc[valid_meta].reset_index(drop=True)
    meta_X = meta_X.loc[valid_meta].reset_index(drop=True)

    configs = [
        ("non_asia_no_be", True, None),
        ("all_hours_be_1.8", False, 1.8),
        ("all_hours_be_2.0", False, 2.0),
        ("non_asia_be_1.8", True, 1.8),
        ("non_asia_be_2.0", True, 2.0),
    ]

    results: list[dict[str, Any]] = []
    for name, ex_asia, be_atr in configs:
        print(f"Running walk-forward variant: {name} (exclude_asia={ex_asia}, be={be_atr})...")
        results.append(
            _eval_variant(
                name=name,
                feat_df=feat_df,
                base_primary_df=ema_primary_df,
                meta_X=meta_X,
                meta_feature_cols=meta_feature_cols,
                exclude_asia=ex_asia,
                be_trigger_atr=be_atr,
            )
        )

    baseline = {}
    if config.PHASE35_REPORT_PATH.exists():
        p35 = json.loads(config.PHASE35_REPORT_PATH.read_text(encoding="utf-8"))
        baseline = p35.get("selected_pure_lgbm_scaled_same_thr", {})

    print("\n=== PHASE 4 WALK-FORWARD ABLATION COMPARISON (PROB-SCALED 0.5x-1.5x, OOS 2021-2026) ===")
    hdr = (
        f"{'Variant':>18} | {'Thr':>4} | {'Trades':>6} | {'BE':>3} | {'WinRate':>7} | "
        f"{'PF':>6} | {'Ret(%)':>8} | {'MaxDD(%)':>8} | {'Sharpe':>6} | {'AUC(sp)':>7} | {'Unfilt PF':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    if baseline:
        print(
            f"{'phase35_baseline':>18} | {baseline.get('threshold', 0):>4.2f} | "
            f"{baseline.get('total_trades', 0):>6} | {0:>3} | "
            f"{baseline.get('win_rate', 0)*100:>6.2f}% | {baseline.get('profit_factor', 0):>6.3f} | "
            f"{baseline.get('total_return_pct', 0):>+7.2f}% | {baseline.get('max_drawdown_pct', 0):>7.2f}% | "
            f"{baseline.get('sharpe_daily', 0):>+6.3f} | {'0.5120':>7} | {'1.065':>9}"
        )

    for r in results:
        sc = r["selected_scaled"]
        uf = r["unfiltered"]
        print(
            f"{r['name']:>18} | {r['selected_thr']:>4.2f} | {sc['total_trades']:>6} | {r['be_exits']:>3} | "
            f"{sc['win_rate']*100:>6.2f}% | {sc['profit_factor']:>6.3f} | "
            f"{sc['total_return_pct']:>+7.2f}% | {sc['max_drawdown_pct']:>7.2f}% | "
            f"{sc['sharpe_daily']:>+6.3f} | {r['roc_auc_spaced']:>7.4f} | {uf['profit_factor']:>9.3f}"
        )

    best_var = max(
        results,
        key=lambda r: (
            r["selected_scaled"]["sharpe_daily"],
            r["selected_scaled"]["profit_factor"],
        ),
    )
    print(f"\n=== TOP VARIANT YEARLY BREAKDOWN: {best_var['name']} (thr={best_var['selected_thr']:.2f}) ===")
    for y in best_var["selected_scaled"]["yearly_summary"]:
        print(
            f"  {y['year']}: trades={y['trades']:>4}, win={y['win_rate']*100:>5.1f}%, "
            f"PF={y['profit_factor']:>5.2f}, net=${y['net_pnl_usd']:>9.2f}"
        )

    out_path = config.MODELS_DIR / "phase4_ablation_report.json"
    out_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "phase35_baseline_scaled": baseline,
                "variants": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved ablation report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
