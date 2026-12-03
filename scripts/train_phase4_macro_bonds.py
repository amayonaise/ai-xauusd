"""Local walk-forward experiment testing US Treasury Bond ETFs (IEF & TLT) macro features."""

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
from src.data_loader import fetch_mt5_rates, load_raw_data, normalize_time_column
from src.features import _atr, _ema, build_features
from src.labeling import create_meta_labels
from src.model import _deduplicate_candidate_positions, _fit_pure_lgbm_meta_model
from src.primary_strategy import build_ema_meta_features, generate_ema_adx_signals

BOND_SYMBOLS = ("IEF", "TLT")


def _ensure_bond_datasets() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    missing = [s for s in BOND_SYMBOLS if not (config.DATA_RAW_DIR / f"{s}_H1.parquet").exists()]
    if missing:
        import MetaTrader5 as mt5

        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed while fetching {missing}: {mt5.last_error()}")
        try:
            for sym in missing:
                print(f"Downloading 25,000 H1 bars for {sym} from local MT5...")
                df = fetch_mt5_rates(sym, "H1", count=25_000, drop_unclosed=True)
                path = config.DATA_RAW_DIR / f"{sym}_H1.parquet"
                df.to_parquet(path, index=False)
                print(
                    f"Saved {sym} ({len(df)} bars): {df['time'].iloc[0]} -> {df['time'].iloc[-1]}"
                )
        finally:
            mt5.shutdown()

    for sym in BOND_SYMBOLS:
        path = config.DATA_RAW_DIR / f"{sym}_H1.parquet"
        out[sym] = pd.read_parquet(path)
    return out


def _prepare_bond_features(bond_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = normalize_time_column(bond_df, "time")
    close = df["close"].astype(float)
    atr_14 = _atr(df, period=14)
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    return (
        pd.DataFrame(
            {
                "close_time": (df["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]"),
                f"{prefix}_close_tmp": close,
                f"{prefix}_ret_1_tmp": np.log(close / close.shift(1)),
                f"{prefix}_ret_6_tmp": np.log(close / close.shift(6)),
                f"{prefix}_ret_24_tmp": np.log(close / close.shift(24)),
                f"{prefix}_trend_tmp": (ema20 - ema50) / (atr_14 + 1e-12),
                f"{prefix}_close_ema50_tmp": (close - ema50) / (atr_14 + 1e-12),
            }
        )
        .sort_values("close_time")
        .reset_index(drop=True)
    )


def _attach_bond_macro_features(
    feat_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    base_meta_X: pd.DataFrame,
    bond_h1: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, list[str]]:
    merged = pd.DataFrame(
        {
            "close_time": (feat_df["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]"),
            "xau_close": feat_df["close"].astype(float),
            "xau_ret_1": feat_df["ret_1"].astype(float),
        }
    ).sort_values("close_time")

    for sym in BOND_SYMBOLS:
        prefix = sym.lower()
        bf = _prepare_bond_features(bond_h1[sym], prefix=prefix)
        merged = pd.merge_asof(
            merged,
            bf,
            on="close_time",
            direction="backward",
            tolerance=pd.Timedelta(hours=120),
        )

    merged = merged.sort_index()
    side = primary_df["primary_side"].astype(float)

    xau_ief_log = np.log(merged["xau_close"] / (merged["ief_close_tmp"] + 1e-12))
    xau_ief_mean = xau_ief_log.rolling(48, min_periods=36).mean()
    xau_ief_std = xau_ief_log.rolling(48, min_periods=36).std()
    xau_ief_zscore_48 = ((xau_ief_log - xau_ief_mean) / (xau_ief_std + 1e-9)).fillna(0.0)

    corr_ief_48 = (
        merged["xau_ret_1"].rolling(48, min_periods=24).corr(merged["ief_ret_1_tmp"]).fillna(0.0)
    )
    corr_tlt_48 = (
        merged["xau_ret_1"].rolling(48, min_periods=24).corr(merged["tlt_ret_1_tmp"]).fillna(0.0)
    )

    macro_df = pd.DataFrame(
        {
            "aligned_ief_ret_6": side * merged["ief_ret_6_tmp"],
            "aligned_ief_ret_24": side * merged["ief_ret_24_tmp"],
            "aligned_tlt_ret_6": side * merged["tlt_ret_6_tmp"],
            "aligned_tlt_ret_24": side * merged["tlt_ret_24_tmp"],
            "aligned_ief_trend": side * merged["ief_trend_tmp"],
            "aligned_tlt_trend": side * merged["tlt_trend_tmp"],
            "aligned_curve_slope_24": side * (merged["tlt_ret_24_tmp"] - merged["ief_ret_24_tmp"]),
            "ief_trend_raw": merged["ief_trend_tmp"],
            "tlt_trend_raw": merged["tlt_trend_tmp"],
            "corr_xau_ief_48": corr_ief_48,
            "corr_xau_tlt_48": corr_tlt_48,
            "xau_ief_zscore_48": xau_ief_zscore_48,
        },
        index=feat_df.index,
    )
    macro_cols = list(macro_df.columns)
    combined = pd.concat([base_meta_X, macro_df], axis=1)
    return combined, macro_cols


def _verify_bond_causality(
    feat_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    base_meta_X: pd.DataFrame,
    bond_h1: dict[str, pd.DataFrame],
) -> None:
    t_cut = feat_df["time"].iloc[len(feat_df) // 2]
    full_X, macro_cols = _attach_bond_macro_features(feat_df, primary_df, base_meta_X, bond_h1)

    pert_bonds: dict[str, pd.DataFrame] = {}
    for sym, bdf in bond_h1.items():
        p = bdf.copy()
        bar_close = pd.to_datetime(p["time"], utc=True) + pd.Timedelta(hours=1)
        after = bar_close > (pd.Timestamp(t_cut) + pd.Timedelta(hours=1))
        for col in ("open", "high", "low", "close"):
            p.loc[after, col] = p.loc[after, col] * 1.47 + 12.3
        pert_bonds[sym] = p

    pert_X, _ = _attach_bond_macro_features(feat_df, primary_df, base_meta_X, pert_bonds)
    mask = feat_df["time"] <= t_cut
    ok = np.allclose(
        full_X.loc[mask, macro_cols].to_numpy(dtype=float),
        pert_X.loc[mask, macro_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    if not ok:
        raise AssertionError("Causality check failed for US Treasury Bond macro features!")
    print(f"Verified strict zero-leakage causality on {len(macro_cols)} bond macro features.")


def _eval_variant(
    name: str,
    feat_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    use_r_weight: bool,
) -> dict[str, Any]:
    cand_mask = (primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices][feature_cols].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()
    r_cand = meta_labels_df["meta_r_mult"].iloc[cand_bar_indices].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), 0.25, 3.0) if use_r_weight else None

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

        model = _fit_pure_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
            sample_weight=weights,
        )

        if len(cand_pos) > 0:
            p_win = model.predict_proba_win(X_cand.iloc[cand_pos])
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

    thr_grid = (
        [0.34, 0.38, 0.42, 0.45, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58]
        if use_r_weight
        else config.PHASE35_THRESHOLD_CANDIDATES
    )
    bt_kwargs = {
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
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

    final_model = _fit_pure_lgbm_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.EMBARGO_BARS + 1,
        embargo_bars=config.EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
        sample_weight=weights,
    )
    importances = pd.Series(
        final_model.clf.feature_importances_,
        index=feature_cols,
    ).sort_values(ascending=False)

    return {
        "name": name,
        "use_r_weight": use_r_weight,
        "num_features": len(feature_cols),
        "roc_auc_all": round(roc_all, 4),
        "roc_auc_spaced": round(roc_spaced, 4),
        "brier": round(brier, 4),
        "selected_thr": best_thr,
        "selected_fixed": best_fixed_summary,
        "selected_scaled": scaled_same_bt.summary,
        "scaled_sweep": scaled_sweep,
        "top_features": [
            {"feature": str(k), "importance": int(v)} for k, v in importances.head(15).items()
        ],
    }


def main() -> int:
    bond_h1 = _ensure_bond_datasets()

    print("Loading raw XAUUSD + intermarket datasets...")
    datasets = load_raw_data()
    xau_h1 = datasets[f"{config.PRIMARY_SYMBOL}_H1"]
    xau_h4 = datasets[f"{config.PRIMARY_SYMBOL}_H4"]
    xau_d1 = datasets[f"{config.PRIMARY_SYMBOL}_D1"]
    intermarket_h1 = {sym: datasets[f"{sym}_H1"] for sym in config.INTERMARKET_SYMBOLS}

    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket_h1, drop_na=True)
    ema_primary_df = generate_ema_adx_signals(feat_df)
    base_meta_X, base_cols = build_ema_meta_features(feat_df, ema_primary_df)

    valid_meta = base_meta_X[base_cols].notna().all(axis=1)
    feat_df = feat_df.loc[valid_meta].reset_index(drop=True)
    ema_primary_df = ema_primary_df.loc[valid_meta].reset_index(drop=True)
    base_meta_X = base_meta_X.loc[valid_meta].reset_index(drop=True)

    _verify_bond_causality(feat_df, ema_primary_df, base_meta_X, bond_h1)
    full_meta_X, macro_cols = _attach_bond_macro_features(
        feat_df, ema_primary_df, base_meta_X, bond_h1
    )
    nan_bond_pct = float(full_meta_X[macro_cols].isna().any(axis=1).mean() * 100.0)
    print(f"Merged {len(macro_cols)} IEF/TLT features across {len(feat_df)} bars (any-NaN rows={nan_bond_pct:.2f}%).")

    meta_labels_df = create_meta_labels(
        feat_df,
        ema_primary_df["primary_side"],
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )

    macro_all_cols = base_cols + macro_cols
    variants = [
        ("base_unweighted", base_cols, False),
        ("macro_unweighted", macro_all_cols, False),
        ("base_r_weighted", base_cols, True),
        ("macro_r_weighted", macro_all_cols, True),
    ]

    results: list[dict[str, Any]] = []
    for name, cols, rw in variants:
        print(f"Running walk-forward variant: {name} ({len(cols)} feats, r_weight={rw})...")
        results.append(
            _eval_variant(
                name=name,
                feat_df=feat_df,
                primary_df=ema_primary_df,
                meta_X=full_meta_X,
                feature_cols=cols,
                meta_labels_df=meta_labels_df,
                use_r_weight=rw,
            )
        )

    print("\n=== US TREASURY BONDS (IEF + TLT) WALK-FORWARD COMPARISON (PROB-SCALED, OOS 2021-2026) ===")
    hdr = (
        f"{'Variant':>18} | {'Feats':>5} | {'Thr':>4} | {'Trades':>6} | {'WinRate':>7} | "
        f"{'PF':>6} | {'Ret(%)':>8} | {'MaxDD(%)':>8} | {'Sharpe':>6} | {'AUC(sp)':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        sc = r["selected_scaled"]
        print(
            f"{r['name']:>18} | {r['num_features']:>5} | {r['selected_thr']:>4.2f} | "
            f"{sc['total_trades']:>6} | {sc['win_rate']*100:>6.2f}% | {sc['profit_factor']:>6.3f} | "
            f"{sc['total_return_pct']:>+7.2f}% | {sc['max_drawdown_pct']:>7.2f}% | "
            f"{sc['sharpe_daily']:>+6.3f} | {r['roc_auc_spaced']:>7.4f}"
        )

    macro_rw = results[-1]
    print("\n=== MACRO R-WEIGHTED >=150-TRADE SWEEP ===")
    for s in macro_rw["scaled_sweep"]:
        if s["total_trades"] >= 150:
            print(
                f"  thr={s['threshold']:.2f}: trades={s['total_trades']:>4}, WR={s['win_rate']*100:>5.1f}%, "
                f"PF={s['profit_factor']:.3f}, Ret={s['total_return_pct']:+.2f}%, "
                f"MaxDD={s['max_drawdown_pct']:.2f}%, Sharpe={s['sharpe_daily']:+.3f}"
            )

    print(f"\n=== MACRO R-WEIGHTED YEARLY (thr={macro_rw['selected_thr']:.2f}) ===")
    for y in macro_rw["selected_scaled"]["yearly_summary"]:
        print(
            f"  {y['year']}: trades={y['trades']:>4}, win={y['win_rate']*100:>5.1f}%, "
            f"PF={y['profit_factor']:>5.2f}, net=${y['net_pnl_usd']:>9.2f}"
        )

    print("\n=== TOP 15 FEATURES IN MACRO_R_WEIGHTED ===")
    for item in macro_rw["top_features"]:
        marker = " [BOND]" if item["feature"] in macro_cols else ""
        print(f"  {item['feature']:<26}: {item['importance']}{marker}")

    out_path = config.MODELS_DIR / "phase4_macro_bond_report.json"
    out_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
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
