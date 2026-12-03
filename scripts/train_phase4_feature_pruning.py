"""Experiment #2: Strictly causal in-fold Walk-Forward Feature Pruning Study.

Evaluates pruning the 39 Phase 4 LightGBM meta-features down to Top K features
(K = 24, 18, 15, 12, 8) using two strictly causal in-fold feature ranking
methods:
  1. ``gain``     - LightGBM split gain from the 39-feature pilot trained on X_tr
  2. ``val_shap`` - Mean |TreeSHAP| on inner validation fold X_va from the pilot

Zero-leakage guarantee:
  - Both pilot fitting and feature ranking use ONLY candidate bars strictly
    before ``test_first_bar_idx - EMBARGO_BARS``.
  - ``("all", 39)`` serves as the exact Phase 4 baseline anchor.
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
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.backtester import BacktestResult, run_backtest
from src.data_loader import load_raw_data
from src.features import build_features
from src.labeling import create_meta_labels
from src.model import _deduplicate_candidate_positions, _make_phase3_lgbm_classifier
from src.primary_strategy import build_ema_meta_features, generate_ema_adx_signals

REPORT_PATH = config.MODELS_DIR / "phase4_feature_pruning_report.json"

VARIANTS: list[tuple[str, int]] = [
    ("all", 39),
    ("gain", 24),
    ("gain", 18),
    ("gain", 15),
    ("gain", 12),
    ("gain", 8),
    ("val_shap", 18),
    ("val_shap", 15),
    ("val_shap", 12),
    ("val_shap", 8),
]


def variant_key(method: str, k: int) -> str:
    return "0_phase4_all_39" if method == "all" else f"{method}_top{k}"


def _prepare_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame]:
    """Load Phase 4 data and construct features, primary signals, and meta-labels."""
    datasets = load_raw_data()
    xau_h1 = datasets[f"{config.PRIMARY_SYMBOL}_H1"]
    xau_h4 = datasets[f"{config.PRIMARY_SYMBOL}_H4"]
    xau_d1 = datasets[f"{config.PRIMARY_SYMBOL}_D1"]
    intermarket_h1 = {
        sym: datasets[f"{sym}_H1"]
        for sym in config.INTERMARKET_SYMBOLS
        if f"{sym}_H1" in datasets
    }

    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket_h1, drop_na=True)
    primary_df = generate_ema_adx_signals(feat_df)
    meta_X, meta_cols = build_ema_meta_features(feat_df, primary_df)

    valid_mask = meta_X[meta_cols].notna().all(axis=1)
    if not bool(valid_mask.all()):
        feat_df = feat_df.loc[valid_mask].reset_index(drop=True)
        primary_df = primary_df.loc[valid_mask].reset_index(drop=True)
        meta_X = meta_X.loc[valid_mask].reset_index(drop=True)

    meta_labels = create_meta_labels(
        feat_df,
        primary_df["primary_side"],
        horizon=config.HORIZON_BARS,
        tp_mult=config.TP_ATR_MULT,
        sl_mult=config.SL_ATR_MULT,
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )
    return feat_df, primary_df, meta_X, meta_cols, meta_labels


def _rank_features_desc(names: list[str], scores: np.ndarray) -> list[str]:
    """Deterministically rank feature names descending by score."""
    indexed = list(zip(names, scores.tolist()))
    indexed.sort(key=lambda item: (-float(item[1]), item[0]))
    return [name for name, _ in indexed]


def _fit_fold_pilot(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    w_va: np.ndarray,
) -> lgb.LGBMClassifier:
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
    return clf


def simulate_100_opsi1(
    trades_df: pd.DataFrame,
    start_year: int,
    risk_pct: float = 0.10,
    max_sl_early: float = 35.0,
    lev: float = 500.0,
) -> dict[str, Any]:
    """Simulate $100 Standard Opsi 1 (Non-Asia 07-23 UTC, Skip SL>$35 if eq<$200, Compound 10%)."""
    if trades_df.empty:
        return {"final_eq": 100.0, "min_eq": 100.0, "max_dd": 0.0, "tr": 0, "sk": 0, "wr": 0.0, "mc": False}
    sub = trades_df.copy()
    sub["entry_dt"] = pd.to_datetime(sub["entry_time"], utc=True)
    sub = sub[(sub["entry_dt"].dt.year >= start_year) & (sub["entry_dt"].dt.hour >= 7)]

    eq, peak, min_eq, max_dd = 100.0, 100.0, 100.0, 0.0
    tr, sk, w, mc = 0, 0, 0, False
    for _, r in sub.iterrows():
        units = float(r["units_oz"])
        if units <= 0:
            continue
        pnl_1oz = float(r["pnl_usd"]) / units
        sl_1oz = float(config.SL_ATR_MULT) * float(r["atr_14"])
        if eq < 200.0 and sl_1oz > max_sl_early:
            sk += 1
            continue
        oz = max(1.0, float(np.floor((eq * risk_pct) / max(sl_1oz, 1e-6))))
        margin = (float(r["entry_price"]) * oz) / lev
        if eq < margin * 1.05:
            mc = True
            break
        eq += pnl_1oz * oz
        tr += 1
        if pnl_1oz > 0:
            w += 1
        if eq <= margin * 0.20:
            eq = max(0.0, eq)
            min_eq = min(min_eq, eq)
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)
            mc = True
            break
        peak = max(peak, eq)
        min_eq = min(min_eq, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0)
    return {
        "final_eq": round(eq, 2),
        "min_eq": round(min_eq, 2),
        "max_dd": round(max_dd, 1),
        "tr": tr,
        "sk": sk,
        "wr": round(w / tr * 100.0, 1) if tr else 0.0,
        "mc": mc,
    }


def _build_probs_matrix(
    oos_sides: np.ndarray,
    oos_p_win: np.ndarray,
    non_asia_mask: np.ndarray | None = None,
) -> np.ndarray:
    sides = oos_sides.copy()
    if non_asia_mask is not None:
        sides[~non_asia_mask] = 0
    probs = np.zeros((len(sides), 3), dtype=float)
    probs[sides == 1, 1] = oos_p_win[sides == 1]
    probs[sides == -1, 2] = oos_p_win[sides == -1]
    probs[sides == 0, 0] = 1.0
    return probs


def _run_bt(oos_df: pd.DataFrame, probs_3col: np.ndarray, threshold: float) -> BacktestResult:
    return run_backtest(
        oos_df,
        probs_3col,
        threshold=threshold,
        prob_sizing=True,
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )


def _summarize_bt(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "trades": int(summary["total_trades"]),
        "win_rate": round(float(summary["win_rate"]), 2),
        "profit_factor": round(float(summary["profit_factor"]), 3),
        "total_return_pct": round(float(summary["total_return_pct"]), 2),
        "max_drawdown_pct": round(float(summary["max_drawdown_pct"]), 2),
        "sharpe_daily": round(float(summary["sharpe_daily"]), 3),
        "expectancy_r": round(float(summary["expectancy_r"]), 4),
    }


def main() -> int:
    t_total = time.perf_counter()
    print("Loading Phase 4 dataset, primary signals, and 39 meta-features...")
    feat_df, primary_df, meta_X, meta_cols, meta_labels = _prepare_dataset()
    assert len(meta_cols) == 39, f"Expected 39 Phase 4 meta-features, got {len(meta_cols)}"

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

    vkeys = [variant_key(m, k) for m, k in VARIANTS]
    oos_p_win_full: dict[str, np.ndarray] = {vk: np.zeros(n_total, dtype=float) for vk in vkeys}
    oos_cand_probs: dict[str, list[np.ndarray]] = {vk: [] for vk in vkeys}

    oos_bars_list: list[np.ndarray] = []
    oos_cand_y: list[np.ndarray] = []
    oos_cand_bars: list[np.ndarray] = []

    fold_records: list[dict[str, Any]] = []
    gain_scores_folds: list[np.ndarray] = []
    shap_scores_folds: list[np.ndarray] = []
    gain_top15_counts: dict[str, int] = {col: 0 for col in meta_cols}
    shap_top15_counts: dict[str, int] = {col: 0 for col in meta_cols}

    fold_idx = 0
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy())
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        fold_idx += 1
        t_first, t_last = int(fold_bars[0]), int(fold_bars[-1])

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

        # Strict causality assertion: rankings & fits cannot touch anything inside embargo or test fold
        assert int(cand_bars[tr_pos].max()) < (t_first - embargo_bars), "Leakage into inner train!"
        assert int(cand_bars[val_pos].max()) < (t_first - embargo_bars), "Leakage into inner val!"
        assert int(cand_bars[tr_pos].max()) < (inner_val_first - embargo_bars), "Train-val embargo violated!"

        X_tr_all, y_tr, w_tr = X_cand.iloc[tr_pos], y_cand[tr_pos], weights[tr_pos]
        X_va_all, y_va, w_va = X_cand.iloc[val_pos], y_cand[val_pos], weights[val_pos]

        # 1. Fit 39-feature pilot ONCE per fold
        pilot = _fit_fold_pilot(X_tr_all, y_tr, w_tr, X_va_all, y_va, w_va)

        # 2. Compute strictly causal in-fold feature rankings on train gain and inner-val TreeSHAP
        gain_scores = np.asarray(pilot.booster_.feature_importance(importance_type="gain"), dtype=float)
        contrib = np.asarray(pilot.booster_.predict(X_va_all, pred_contrib=True), dtype=float)
        shap_scores = np.mean(np.abs(contrib[:, : len(meta_cols)]), axis=0)

        gain_order = _rank_features_desc(meta_cols, gain_scores)
        shap_order = _rank_features_desc(meta_cols, shap_scores)

        gain_scores_folds.append(gain_scores)
        shap_scores_folds.append(shap_scores)
        for col in gain_order[:15]:
            gain_top15_counts[col] += 1
        for col in shap_order[:15]:
            shap_top15_counts[col] += 1

        cand_pos = np.flatnonzero((cand_bars >= t_first) & (cand_bars <= t_last))
        fc_bars = cand_bars[cand_pos]
        X_te_all = X_cand.iloc[cand_pos]

        # 3. Evaluate all variants in this fold
        for method, k in VARIANTS:
            vk = variant_key(method, k)
            if method == "all":
                clf = pilot
                sel_cols = meta_cols
            else:
                sel_cols = gain_order[:k] if method == "gain" else shap_order[:k]
                clf = _fit_fold_pilot(
                    X_tr_all[sel_cols], y_tr, w_tr, X_va_all[sel_cols], y_va, w_va
                )

            if len(cand_pos) > 0:
                p_win = np.clip(clf.predict_proba(X_te_all[sel_cols])[:, 1], 1e-6, 1.0 - 1e-6)
                oos_p_win_full[vk][fc_bars] = p_win
                oos_cand_probs[vk].append(p_win)

        if len(cand_pos) > 0:
            oos_cand_y.append(y_cand[cand_pos])
            oos_cand_bars.append(fc_bars)
        oos_bars_list.append(fold_bars)

        fold_records.append(
            {
                "fold": fold_idx,
                "start": str(times.iloc[t_first]),
                "end": str(times.iloc[t_last]),
                "n_train": int(len(tr_pos)),
                "n_val": int(len(val_pos)),
                "n_test_cand": int(len(cand_pos)),
                "gain_top5": gain_order[:5],
                "shap_top5": shap_order[:5],
            }
        )
        cur_start = cur_end

    print(f"Completed {fold_idx} walk-forward folds across {len(VARIANTS)} variants in {time.perf_counter() - t_total:.1f}s.")
    print("Running OOS backtests & $100 Standard Opsi 1 simulations...")

    cat_bars = np.concatenate(oos_bars_list)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    next_hr = (oos_df["time"] + pd.Timedelta(hours=1)).dt.hour.to_numpy()
    non_asia_mask = next_hr >= 7

    cat_y = np.concatenate(oos_cand_y)
    cat_cbars = np.concatenate(oos_cand_bars)
    sp_rel = _deduplicate_candidate_positions(cat_cbars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)

    variant_results: list[dict[str, Any]] = []
    for method, k in VARIANTS:
        vk = variant_key(method, k)
        cat_probs = np.concatenate(oos_cand_probs[vk])
        roc_all = float(roc_auc_score(cat_y, cat_probs))
        roc_sp = float(roc_auc_score(cat_y[sp_rel], cat_probs[sp_rel]))
        brier = float(brier_score_loss(cat_y, cat_probs))

        oos_p_win = oos_p_win_full[vk][cat_bars]
        probs_all = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=None)
        probs_opsi1 = _build_probs_matrix(oos_sides, oos_p_win, non_asia_mask=non_asia_mask)

        bt_50 = _run_bt(oos_df, probs_all, threshold=0.50)
        bt_52 = _run_bt(oos_df, probs_all, threshold=0.52)
        bt_opsi1_52 = _run_bt(oos_df, probs_opsi1, threshold=0.52)

        std100_opsi1 = {str(yr): simulate_100_opsi1(bt_52.trades_df, start_year=yr) for yr in (2024, 2025, 2026)}

        variant_results.append(
            {
                "variant": vk,
                "method": method,
                "n_features": k,
                "roc_auc_all": round(roc_all, 4),
                "roc_auc_spaced": round(roc_sp, 4),
                "brier": round(brier, 4),
                "all_050": _summarize_bt(bt_50.summary),
                "all_052": _summarize_bt(bt_52.summary),
                "opsi1_052": _summarize_bt(bt_opsi1_52.summary),
                "std100_opsi1": std100_opsi1,
            }
        )

    # Feature stability table across folds
    gain_mat = np.vstack(gain_scores_folds)  # (n_folds, 39)
    shap_mat = np.vstack(shap_scores_folds)  # (n_folds, 39)
    gain_norm = gain_mat / np.maximum(gain_mat.sum(axis=1, keepdims=True), 1e-12)
    shap_norm = shap_mat / np.maximum(shap_mat.sum(axis=1, keepdims=True), 1e-12)

    feature_stability: list[dict[str, Any]] = []
    for idx, col in enumerate(meta_cols):
        feature_stability.append(
            {
                "feature": col,
                "shap_top15_folds": int(shap_top15_counts[col]),
                "gain_top15_folds": int(gain_top15_counts[col]),
                "mean_shap_share_pct": round(float(shap_norm[:, idx].mean() * 100.0), 2),
                "mean_gain_share_pct": round(float(gain_norm[:, idx].mean() * 100.0), 2),
            }
        )
    feature_stability.sort(
        key=lambda r: (
            -r["shap_top15_folds"],
            -r["gain_top15_folds"],
            -r["mean_shap_share_pct"],
            -r["mean_gain_share_pct"],
            r["feature"],
        )
    )

    # Print formatted tables
    print("\n" + "=" * 116)
    print("EXPERIMENT #2: WALK-FORWARD FEATURE PRUNING BENCHMARK (39 -> Top K)")
    print("=" * 116)
    header = (
        f"{'Variant':<16} | {'K':>2} | {'AUC(sp)':>7} | "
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
            f"{r['variant']:<16} | {r['n_features']:>2} | {r['roc_auc_spaced']:>7.4f} | "
            f"{a50['trades']:>3} {a50['profit_factor']:>5.3f} {a50['total_return_pct']:>+7.2f}% {a50['max_drawdown_pct']:>5.2f}% {a50['sharpe_daily']:>+5.2f} | "
            f"{a52['trades']:>3} {a52['profit_factor']:>5.3f} {a52['total_return_pct']:>+7.2f}% {a52['max_drawdown_pct']:>5.2f}% {a52['sharpe_daily']:>+5.2f} | "
            f"{o52['trades']:>3} {o52['profit_factor']:>5.3f} {o52['total_return_pct']:>+6.2f}% {o52['max_drawdown_pct']:>5.2f}%"
        )

    print("\n" + "=" * 96)
    print("$100 STANDARD ACCOUNT (Lev 1:500, Non-Asia 07-23 UTC, Skip SL>$35 if eq<$200, Risk 10%)")
    print("=" * 96)
    h2 = f"{'Variant':<16} | {'2024->Now (Final / Min / DD / Tr)':<34} | {'2025->Now (Final / DD)':<22} | {'2026->Now (Final / Min / DD)'}"
    print(h2)
    print("-" * len(h2))
    for r in variant_results:
        s24 = r["std100_opsi1"]["2024"]
        s25 = r["std100_opsi1"]["2025"]
        s26 = r["std100_opsi1"]["2026"]
        print(
            f"{r['variant']:<16} | "
            f"${s24['final_eq']:>8.2f} / ${s24['min_eq']:>5.1f} / {s24['max_dd']:>4.1f}% / {s24['tr']:>3}tr | "
            f"${s25['final_eq']:>8.2f} / {s25['max_dd']:>4.1f}% | "
            f"${s26['final_eq']:>7.2f} / ${s26['min_eq']:>5.1f} / {s26['max_dd']:>4.1f}%"
        )

    print("\n" + "=" * 84)
    print(f"FEATURE STABILITY ACROSS {fold_idx} EXPANDING FOLDS (TOP 15 STABLE vs BOTTOM 10 WEAKEST)")
    print("=" * 84)
    print("TOP 15 MOST STABLE FEATURES:")
    for rank, row in enumerate(feature_stability[:15], start=1):
        print(
            f"  {rank:>2}. {row['feature']:<28} | SHAP Top15: {row['shap_top15_folds']:>2}/{fold_idx} ({row['mean_shap_share_pct']:>5.2f}%) "
            f"| Gain Top15: {row['gain_top15_folds']:>2}/{fold_idx} ({row['mean_gain_share_pct']:>5.2f}%)"
        )
    print("\nBOTTOM 10 WEAKEST / NOISE CANDIDATES:")
    for rank, row in enumerate(feature_stability[-10:], start=len(feature_stability) - 9):
        print(
            f"  {rank:>2}. {row['feature']:<28} | SHAP Top15: {row['shap_top15_folds']:>2}/{fold_idx} ({row['mean_shap_share_pct']:>5.2f}%) "
            f"| Gain Top15: {row['gain_top15_folds']:>2}/{fold_idx} ({row['mean_gain_share_pct']:>5.2f}%)"
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_folds": fold_idx,
        "oos_period": {"start": str(oos_df["time"].iloc[0]), "end": str(oos_df["time"].iloc[-1])},
        "variants": variant_results,
        "feature_stability": feature_stability,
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
