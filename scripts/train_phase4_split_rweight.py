"""Walk-forward experiment testing Split BUY/SELL LightGBM and R-multiple sample weighting."""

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


def _fit_and_score_side(
    X_side: pd.DataFrame,
    y_side: np.ndarray,
    bar_idx_side: np.ndarray,
    test_first_bar_idx: int,
    test_last_bar_idx: int,
    weights_side: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.flatnonzero(
        (bar_idx_side >= test_first_bar_idx) & (bar_idx_side <= test_last_bar_idx)
    )
    model = _fit_pure_lgbm_meta_model(
        X_cand=X_side,
        y_cand=y_side,
        bar_indices=bar_idx_side,
        test_first_bar_idx=test_first_bar_idx,
        embargo_bars=config.EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
        sample_weight=weights_side,
    )
    if len(pos) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    return pos, model.predict_proba_win(X_side.iloc[pos])


def _eval_meta_experiment(
    name: str,
    feat_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    split_sides: bool,
    use_r_weight: bool,
    be_trigger_atr: float | None,
) -> dict[str, Any]:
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
    sides_cand = primary_df["primary_side"].iloc[cand_bar_indices].astype(int).to_numpy()
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()
    r_cand = meta_labels_df["meta_r_mult"].iloc[cand_bar_indices].astype(float).to_numpy()

    use_cols = [c for c in meta_feature_cols if not (split_sides and c == "side")]
    X_cand = meta_X.iloc[cand_bar_indices][use_cols].reset_index(drop=True)
    weights = np.clip(np.abs(r_cand), 0.25, 3.0) if use_r_weight else None

    if split_sides:
        buy_sel = sides_cand == 1
        sell_sel = sides_cand == -1
        X_buy = X_cand.loc[buy_sel].reset_index(drop=True)
        y_buy = y_cand[buy_sel]
        bars_buy = cand_bar_indices[buy_sel]
        w_buy = weights[buy_sel] if weights is not None else None

        X_sell = X_cand.loc[sell_sel].reset_index(drop=True)
        y_sell = y_cand[sell_sel]
        bars_sell = cand_bar_indices[sell_sel]
        w_sell = weights[sell_sel] if weights is not None else None

    n_total = len(feat_df)
    times = feat_df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_sides_list: list[np.ndarray] = []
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

        if split_sides:
            b_pos, b_probs = _fit_and_score_side(
                X_buy, y_buy, bars_buy, test_first_bar_idx, test_last_bar_idx, w_buy
            )
            s_pos, s_probs = _fit_and_score_side(
                X_sell, y_sell, bars_sell, test_first_bar_idx, test_last_bar_idx, w_sell
            )
            if len(b_pos) > 0:
                oos_p_win_full[bars_buy[b_pos]] = b_probs
            if len(s_pos) > 0:
                oos_p_win_full[bars_sell[s_pos]] = s_probs
            if len(cand_pos) > 0:
                fold_cand_bars = cand_bar_indices[cand_pos]
                p_win = oos_p_win_full[fold_cand_bars]
                oos_cand_probs_list.append(p_win)
                oos_cand_y_list.append(y_cand[cand_pos])
                oos_cand_sides_list.append(sides_cand[cand_pos])
                oos_cand_bars_list.append(fold_cand_bars)
        else:
            _, p_win = _fit_and_score_side(
                X_cand, y_cand, cand_bar_indices, test_first_bar_idx, test_last_bar_idx, weights
            )
            if len(cand_pos) > 0:
                fold_cand_bars = cand_bar_indices[cand_pos]
                oos_p_win_full[fold_cand_bars] = p_win
                oos_cand_probs_list.append(p_win)
                oos_cand_y_list.append(y_cand[cand_pos])
                oos_cand_sides_list.append(sides_cand[cand_pos])
                oos_cand_bars_list.append(fold_cand_bars)

        oos_bar_indices.append(fold_bars)
        cur_start = cur_end

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_sides = np.concatenate(oos_cand_sides_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP
    )
    roc_all = float(roc_auc_score(cat_cand_y, cat_cand_probs))
    roc_spaced = float(roc_auc_score(cat_cand_y[spaced_rel], cat_cand_probs[spaced_rel]))
    buy_mask = cat_cand_sides == 1
    sell_mask = cat_cand_sides == -1
    roc_buy = (
        float(roc_auc_score(cat_cand_y[buy_mask], cat_cand_probs[buy_mask]))
        if len(np.unique(cat_cand_y[buy_mask])) == 2
        else 0.5
    )
    roc_sell = (
        float(roc_auc_score(cat_cand_y[sell_mask], cat_cand_probs[sell_mask]))
        if len(np.unique(cat_cand_y[sell_mask])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))

    n_oos = len(oos_df)
    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_sides == 1, 1] = oos_p_win[oos_sides == 1]
    meta_probs[oos_sides == -1, 2] = oos_p_win[oos_sides == -1]
    meta_probs[oos_sides == 0, 0] = 1.0

    thr_grid = (
        [0.34, 0.38, 0.42, 0.45, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.61]
        if use_r_weight
        else config.PHASE35_THRESHOLD_CANDIDATES
    )

    bt_kwargs = {
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
        "be_trigger_atr": be_trigger_atr,
    }

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in thr_grid:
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

    tdf = scaled_same_bt.trades_df
    side_pnl = {}
    if not tdf.empty:
        for side_name, grp in tdf.groupby("side"):
            side_pnl[str(side_name)] = {
                "trades": int(len(grp)),
                "win_rate": round(float((grp["pnl_usd"] > 0.0).mean()), 4),
                "net_pnl_usd": round(float(grp["pnl_usd"].sum()), 2),
                "avg_r": round(float(grp["r_multiple"].mean()), 4),
            }

    return {
        "name": name,
        "split_sides": split_sides,
        "use_r_weight": use_r_weight,
        "be_trigger_atr": be_trigger_atr,
        "oos_candidates": int(len(cat_cand_y)),
        "roc_auc_all": round(roc_all, 4),
        "roc_auc_spaced": round(roc_spaced, 4),
        "roc_auc_buy": round(roc_buy, 4),
        "roc_auc_sell": round(roc_sell, 4),
        "brier": round(brier, 4),
        "selected_thr": best_thr,
        "selected_fixed": best_fixed_summary,
        "selected_scaled": scaled_same_bt.summary,
        "side_breakdown": side_pnl,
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
        ("r_weighted_joint", False, True, None),
        ("split_buy_sell", True, False, None),
        ("split_buy_sell_rweight", True, True, None),
        ("split_buy_sell_be_2.0", True, False, 2.0),
    ]

    results: list[dict[str, Any]] = []
    for name, sp, rw, be in configs:
        print(f"Running walk-forward variant: {name} (split={sp}, r_weight={rw}, be={be})...")
        results.append(
            _eval_meta_experiment(
                name=name,
                feat_df=feat_df,
                primary_df=ema_primary_df,
                meta_X=meta_X,
                meta_feature_cols=meta_feature_cols,
                split_sides=sp,
                use_r_weight=rw,
                be_trigger_atr=be,
            )
        )

    baseline = {}
    if config.PHASE35_REPORT_PATH.exists():
        p35 = json.loads(config.PHASE35_REPORT_PATH.read_text(encoding="utf-8"))
        baseline = p35.get("selected_pure_lgbm_scaled_same_thr", {})

    print("\n=== SPLIT BUY/SELL & R-WEIGHT WALK-FORWARD COMPARISON (PROB-SCALED, OOS 2021-2026) ===")
    hdr = (
        f"{'Variant':>24} | {'Thr':>4} | {'Trades':>6} | {'WinRate':>7} | {'PF':>6} | "
        f"{'Ret(%)':>8} | {'MaxDD(%)':>8} | {'Sharpe':>6} | {'AUC(sp)':>7} | {'AUC_B/S':>13}"
    )
    print(hdr)
    print("-" * len(hdr))
    if baseline:
        print(
            f"{'phase35_baseline':>24} | {baseline.get('threshold', 0):>4.2f} | "
            f"{baseline.get('total_trades', 0):>6} | "
            f"{baseline.get('win_rate', 0)*100:>6.2f}% | {baseline.get('profit_factor', 0):>6.3f} | "
            f"{baseline.get('total_return_pct', 0):>+7.2f}% | {baseline.get('max_drawdown_pct', 0):>7.2f}% | "
            f"{baseline.get('sharpe_daily', 0):>+6.3f} | {'0.5120':>7} | {'—':>13}"
        )

    for r in results:
        sc = r["selected_scaled"]
        auc_bs = f"{r['roc_auc_buy']:.3f}/{r['roc_auc_sell']:.3f}"
        print(
            f"{r['name']:>24} | {r['selected_thr']:>4.2f} | {sc['total_trades']:>6} | "
            f"{sc['win_rate']*100:>6.2f}% | {sc['profit_factor']:>6.3f} | "
            f"{sc['total_return_pct']:>+7.2f}% | {sc['max_drawdown_pct']:>7.2f}% | "
            f"{sc['sharpe_daily']:>+6.3f} | {r['roc_auc_spaced']:>7.4f} | {auc_bs:>13}"
        )

    best_var = max(
        results,
        key=lambda r: (
            r["selected_scaled"]["sharpe_daily"],
            r["selected_scaled"]["profit_factor"],
        ),
    )
    print(f"\n=== TOP VARIANT YEARLY & SIDE BREAKDOWN: {best_var['name']} (thr={best_var['selected_thr']:.2f}) ===")
    for s_name, s_info in best_var["side_breakdown"].items():
        print(f"  {s_name}: trades={s_info['trades']}, win={s_info['win_rate']*100:.1f}%, net=${s_info['net_pnl_usd']:.2f}, avg_r={s_info['avg_r']:+.4f}R")
    for y in best_var["selected_scaled"]["yearly_summary"]:
        print(
            f"  {y['year']}: trades={y['trades']:>4}, win={y['win_rate']*100:>5.1f}%, "
            f"PF={y['profit_factor']:>5.2f}, net=${y['net_pnl_usd']:>9.2f}"
        )

    out_path = config.MODELS_DIR / "phase4_split_rweight_report.json"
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
    print(f"\nSaved report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
