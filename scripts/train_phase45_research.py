"""Walk-forward research benchmarking principled Phase 4 upgrades (Non-Asia, BE, ExtraTrees Ensemble, Rolling 4Y)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.backtester import run_backtest
from src.data_loader import load_raw_data
from src.features import build_features
from src.labeling import create_meta_labels
from src.model import _deduplicate_candidate_positions, _make_phase3_lgbm_classifier
from src.primary_strategy import build_ema_meta_features, generate_ema_adx_signals

THR_GRID = [0.42, 0.45, 0.48, 0.50, 0.52, 0.54, 0.56]


def _fit_fold_model(
    X_cand: pd.DataFrame,
    y_cand: np.ndarray,
    weights: np.ndarray,
    bar_indices: np.ndarray,
    test_first_bar_idx: int,
    times: pd.Series,
    use_ensemble: bool,
    rolling_days: int | None,
) -> tuple[lgb.LGBMClassifier, Pipeline | None]:
    embargo_limit = test_first_bar_idx - config.EMBARGO_BARS
    elig_mask = bar_indices < embargo_limit
    if rolling_days is not None:
        cutoff_time = times.iloc[test_first_bar_idx] - pd.Timedelta(days=rolling_days)
        elig_mask = elig_mask & (times.iloc[bar_indices].to_numpy() >= cutoff_time)

    eligible_pos = np.flatnonzero(elig_mask)
    if len(eligible_pos) < 200:
        raise ValueError(f"Insufficient eligible candidates ({len(eligible_pos)}) at bar {test_first_bar_idx}")

    spaced_rel = _deduplicate_candidate_positions(
        bar_indices[eligible_pos], min_step=config.PHASE3_TRAIN_CANDIDATE_STEP
    )
    spaced_pos = eligible_pos[spaced_rel]
    if len(spaced_pos) < 160:
        spaced_pos = eligible_pos

    n_spaced = len(spaced_pos)
    val_count = max(80, int(n_spaced * config.VAL_FRACTION))
    if n_spaced - val_count < 80:
        val_count = max(40, n_spaced // 5)

    val_pos = spaced_pos[-val_count:]
    inner_val_first_bar = int(bar_indices[val_pos[0]])
    tr_pos = spaced_pos[bar_indices[spaced_pos] < (inner_val_first_bar - config.EMBARGO_BARS)]
    if len(tr_pos) < 80:
        raise ValueError(f"Insufficient inner-train spaced candidates ({len(tr_pos)})")

    X_tr, y_tr, w_tr = X_cand.iloc[tr_pos], y_cand[tr_pos], weights[tr_pos]
    X_va, y_va, w_va = X_cand.iloc[val_pos], y_cand[val_pos], weights[val_pos]

    clf = _make_phase3_lgbm_classifier()
    clf.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        eval_X=X_va,
        eval_y=y_va,
        eval_sample_weight=[w_va],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    et_pipe: Pipeline | None = None
    if use_ensemble:
        et_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "et",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        max_depth=5,
                        min_samples_leaf=40,
                        max_features=0.6,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        et_pipe.fit(X_tr, y_tr, et__sample_weight=w_tr)

    return clf, et_pipe


def _predict_probs(
    clf: lgb.LGBMClassifier,
    et_pipe: Pipeline | None,
    X_rows: pd.DataFrame,
) -> np.ndarray:
    p_lgb = np.clip(clf.predict_proba(X_rows)[:, 1], 1e-6, 1.0 - 1e-6)
    if et_pipe is None:
        return p_lgb
    p_et = np.clip(et_pipe.predict_proba(X_rows)[:, 1], 1e-6, 1.0 - 1e-6)
    return 0.5 * p_lgb + 0.5 * p_et


def _eval_variant(
    name: str,
    feat_df: pd.DataFrame,
    base_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    exclude_asia: bool,
    be_trigger_atr: float | None,
    use_ensemble: bool,
    rolling_days: int | None,
) -> dict[str, Any]:
    primary_df = base_primary_df.copy()
    if exclude_asia:
        next_entry_hour = (feat_df["time"] + pd.Timedelta(hours=1)).dt.hour
        primary_df.loc[next_entry_hour < 7, "primary_side"] = 0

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
    X_cand = meta_X.iloc[cand_bar_indices][meta_feature_cols].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()
    r_cand = meta_labels_df["meta_r_mult"].iloc[cand_bar_indices].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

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

        clf, et_pipe = _fit_fold_model(
            X_cand=X_cand,
            y_cand=y_cand,
            weights=weights,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            times=times,
            use_ensemble=use_ensemble,
            rolling_days=rolling_days,
        )

        if len(cand_pos) > 0:
            p_win = _predict_probs(clf, et_pipe, X_cand.iloc[cand_pos])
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

    spaced_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP
    )
    roc_all = float(roc_auc_score(cat_cand_y, cat_cand_probs))
    roc_spaced = float(roc_auc_score(cat_cand_y[spaced_rel], cat_cand_probs[spaced_rel]))
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))

    n_oos = len(oos_df)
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

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in THR_GRID:
        bt_fix = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_scaled_by_thr[thr] = bt_scl

    summary_50 = bt_scaled_by_thr[0.50].summary
    eligible = [s for s in scaled_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION]
    best_scaled = max(
        eligible if eligible else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_bt = bt_scaled_by_thr[float(best_scaled["threshold"])]

    side_pnl_best = {}
    if not best_bt.trades_df.empty:
        for side_name, grp in best_bt.trades_df.groupby("side"):
            side_pnl_best[str(side_name)] = {
                "trades": int(len(grp)),
                "win_rate": round(float((grp["pnl_usd"] > 0.0).mean()), 4),
                "net_pnl_usd": round(float(grp["pnl_usd"].sum()), 2),
                "avg_r": round(float(grp["r_multiple"].mean()), 4),
            }

    return {
        "name": name,
        "exclude_asia": exclude_asia,
        "be_trigger_atr": be_trigger_atr,
        "use_ensemble": use_ensemble,
        "rolling_days": rolling_days,
        "oos_candidates": int(len(cat_cand_y)),
        "roc_auc_all": round(roc_all, 4),
        "roc_auc_spaced": round(roc_spaced, 4),
        "brier": round(brier, 4),
        "scaled_at_050": summary_50,
        "best_scaled_150plus": best_scaled,
        "best_side_breakdown": side_pnl_best,
        "scaled_sweep": scaled_sweep,
        "fixed_sweep": fixed_sweep,
    }


def main() -> int:
    print("Loading raw Parquet datasets...")
    datasets = load_raw_data()
    xau_h1 = datasets[f"{config.PRIMARY_SYMBOL}_H1"]
    xau_h4 = datasets[f"{config.PRIMARY_SYMBOL}_H4"]
    xau_d1 = datasets[f"{config.PRIMARY_SYMBOL}_D1"]
    intermarket_h1 = {sym: datasets[f"{sym}_H1"] for sym in config.INTERMARKET_SYMBOLS}

    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket_h1, drop_na=True)
    ema_primary_df = generate_ema_adx_signals(feat_df)
    meta_X, meta_feature_cols = build_ema_meta_features(feat_df, ema_primary_df)

    valid_meta = meta_X[meta_feature_cols].notna().all(axis=1)
    feat_df = feat_df.loc[valid_meta].reset_index(drop=True)
    ema_primary_df = ema_primary_df.loc[valid_meta].reset_index(drop=True)
    meta_X = meta_X.loc[valid_meta].reset_index(drop=True)

    configs = [
        ("rweight_non_asia", True, None, False, None),
        ("rweight_non_asia_be2.0", True, 2.0, False, None),
        ("rweight_non_asia_ens", True, None, True, None),
        ("rweight_all_hours_ens", False, None, True, None),
        ("rweight_non_asia_roll4y", True, None, False, 1460),
    ]

    results: list[dict[str, Any]] = []
    for name, ex_asia, be_atr, ens, roll in configs:
        print(f"Running {name} (non_asia={ex_asia}, be={be_atr}, ens={ens}, roll={roll})...")
        results.append(
            _eval_variant(
                name=name,
                feat_df=feat_df,
                base_primary_df=ema_primary_df,
                meta_X=meta_X,
                meta_feature_cols=meta_feature_cols,
                exclude_asia=ex_asia,
                be_trigger_atr=be_atr,
                use_ensemble=ens,
                rolling_days=roll,
            )
        )

    p4_base = {}
    if config.PHASE4_REPORT_PATH.exists():
        p4_rep = json.loads(config.PHASE4_REPORT_PATH.read_text(encoding="utf-8"))
        p4_base = p4_rep.get("selected_pure_lgbm_scaled_same_thr", {})

    print("\n=== COMPARISON AT PRINCIPLED THRESHOLD thr=0.50 (PROB-SCALED, OOS 2021-2026) ===")
    hdr = f"{'Variant':>24} | {'Trades':>6} | {'WinRate':>7} | {'PF':>6} | {'Ret(%)':>8} | {'MaxDD(%)':>8} | {'Sharpe':>6} | {'AUC(sp)':>7}"
    print(hdr)
    print("-" * len(hdr))
    if p4_base:
        print(
            f"{'phase4_baseline (0.50)':>24} | {p4_base.get('total_trades', 0):>6} | "
            f"{p4_base.get('win_rate', 0)*100:>6.2f}% | {p4_base.get('profit_factor', 0):>6.3f} | "
            f"{p4_base.get('total_return_pct', 0):>+7.2f}% | {p4_base.get('max_drawdown_pct', 0):>7.2f}% | "
            f"{p4_base.get('sharpe_daily', 0):>+6.3f} | {'0.5149':>7}"
        )
    for r in results:
        s = r["scaled_at_050"]
        print(
            f"{r['name']:>24} | {s['total_trades']:>6} | {s['win_rate']*100:>6.2f}% | "
            f"{s['profit_factor']:>6.3f} | {s['total_return_pct']:>+7.2f}% | "
            f"{s['max_drawdown_pct']:>7.2f}% | {s['sharpe_daily']:>+6.3f} | {r['roc_auc_spaced']:>7.4f}"
        )

    print("\n=== BEST >=150-TRADE THRESHOLD PER VARIANT (PROB-SCALED) ===")
    hdr2 = f"{'Variant':>24} | {'Thr':>4} | {'Trades':>6} | {'WinRate':>7} | {'PF':>6} | {'Ret(%)':>8} | {'MaxDD(%)':>8} | {'Sharpe':>6}"
    print(hdr2)
    print("-" * len(hdr2))
    for r in results:
        s = r["best_scaled_150plus"]
        print(
            f"{r['name']:>24} | {s['threshold']:>4.2f} | {s['total_trades']:>6} | "
            f"{s['win_rate']*100:>6.2f}% | {s['profit_factor']:>6.3f} | "
            f"{s['total_return_pct']:>+7.2f}% | {s['max_drawdown_pct']:>7.2f}% | {s['sharpe_daily']:>+6.3f}"
        )

    best_var = max(
        results,
        key=lambda r: (
            r["best_scaled_150plus"]["sharpe_daily"],
            r["best_scaled_150plus"]["profit_factor"],
        ),
    )
    bs = best_var["best_scaled_150plus"]
    print(f"\n=== TOP VARIANT DETAIL: {best_var['name']} (thr={bs['threshold']:.2f}) ===")
    for s_name, s_info in best_var["best_side_breakdown"].items():
        print(
            f"  {s_name}: trades={s_info['trades']}, win={s_info['win_rate']*100:.1f}%, "
            f"net=${s_info['net_pnl_usd']:.2f}, avg_r={s_info['avg_r']:+.4f}R"
        )
    for y in bs["yearly_summary"]:
        print(
            f"  {y['year']}: trades={y['trades']:>4}, win={y['win_rate']*100:>5.1f}%, "
            f"PF={y['profit_factor']:>5.2f}, net=${y['net_pnl_usd']:>9.2f}"
        )

    out_path = config.MODELS_DIR / "phase45_research_report.json"
    out_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "phase4_baseline_050": p4_base,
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
