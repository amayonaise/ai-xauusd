"""CLI entrypoint for London/NY Session Breakout H1 + Pure LightGBM Meta-AI walk-forward research."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import load_raw_data
from src.features import build_features
from src.labeling import create_meta_labels
from src.model import run_session_breakout_walk_forward
from src.primary_strategy import (
    build_session_breakout_meta_features,
    generate_session_breakout_signals,
)


def _print_yearly(title: str, yearly_summary: list[dict]) -> None:
    print(f"\n=== {title} ===")
    for y in yearly_summary:
        print(
            f"  {y['year']}: trades={y['trades']:>4}, win={y['win_rate']*100:>5.1f}%, "
            f"PF={y['profit_factor']:>5.2f}, net=${y['net_pnl_usd']:>9.2f}"
        )


def _print_sweep(title: str, rows: list[dict], baseline: dict) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Model / Thr':>15} | {'Trades':>6} | {'Buy/Sell':>9} | {'WinRate':>7} | "
        f"{'PF':>6} | {'Exp($)':>8} | {'Exp(R)':>7} | {'Ret(%)':>8} | {'MaxDD(%)':>8} | {'Sharpe':>6} | {'Swap($)':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    bs_b = f"{baseline['buy_trades']}/{baseline['sell_trades']}"
    print(
        f"{'Unfilt SB H1':>15} | {baseline['total_trades']:>6} | {bs_b:>9} | "
        f"{baseline['win_rate']*100:>6.2f}% | {baseline['profit_factor']:>6.3f} | "
        f"{baseline['expectancy_usd']:>8.2f} | {baseline['expectancy_r']:>7.4f} | "
        f"{baseline['total_return_pct']:>7.2f}% | {baseline['max_drawdown_pct']:>7.2f}% | "
        f"{baseline['sharpe_daily']:>6.3f} | {baseline['total_swap_usd']:>8.2f}"
    )
    for s in rows:
        bs = f"{s['buy_trades']}/{s['sell_trades']}"
        print(
            f"{s['threshold']:>15.2f} | {s['total_trades']:>6} | {bs:>9} | "
            f"{s['win_rate']*100:>6.2f}% | {s['profit_factor']:>6.3f} | "
            f"{s['expectancy_usd']:>8.2f} | {s['expectancy_r']:>7.4f} | "
            f"{s['total_return_pct']:>7.2f}% | {s['max_drawdown_pct']:>7.2f}% | "
            f"{s['sharpe_daily']:>6.3f} | {s['total_swap_usd']:>8.2f}"
        )


def main() -> int:
    print("Loading raw Parquet datasets...")
    datasets = load_raw_data()

    xau_h1 = datasets[f"{config.PRIMARY_SYMBOL}_H1"]
    xau_h4 = datasets[f"{config.PRIMARY_SYMBOL}_H4"]
    xau_d1 = datasets[f"{config.PRIMARY_SYMBOL}_D1"]
    intermarket_h1 = {sym: datasets[f"{sym}_H1"] for sym in config.INTERMARKET_SYMBOLS}

    print("Building strictly causal MTF + intermarket features...")
    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket_h1, drop_na=True)

    sb_primary_df = generate_session_breakout_signals(feat_df)
    meta_X, meta_feature_cols = build_session_breakout_meta_features(feat_df, sb_primary_df)

    valid_meta = meta_X[meta_feature_cols].notna().all(axis=1)
    feat_df = feat_df.loc[valid_meta].reset_index(drop=True)
    sb_primary_df = sb_primary_df.loc[valid_meta].reset_index(drop=True)
    meta_X = meta_X.loc[valid_meta].reset_index(drop=True)

    print(f"Aligned Session Breakout H1 matrix: {len(feat_df)} bars x {len(meta_feature_cols)} meta-features")
    print(
        f"Generating SB Meta-Labels (Asia={config.SB_ASIA_START_UTC:02d}-{config.SB_ASIA_END_UTC:02d} UTC, "
        f"Breakout={config.SB_BREAKOUT_START_UTC:02d}-{config.SB_BREAKOUT_END_UTC:02d} UTC, "
        f"TP={config.SB_TP_ATR_MULT} ATR, SL={config.SB_SL_ATR_MULT} ATR, H={config.SB_HORIZON_BARS}h)..."
    )
    meta_labels_df = create_meta_labels(
        feat_df,
        sb_primary_df["primary_side"],
        horizon=config.SB_HORIZON_BARS,
        tp_mult=config.SB_TP_ATR_MULT,
        sl_mult=config.SB_SL_ATR_MULT,
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )

    print("Running expanding walk-forward London/NY Session Breakout H1 Pure LightGBM Meta-AI...")
    result = run_session_breakout_walk_forward(
        df=feat_df,
        sb_primary_df=sb_primary_df,
        meta_X=meta_X,
        meta_feature_cols=meta_feature_cols,
        meta_labels_df=meta_labels_df,
    )
    report = result["report"]
    clf_diag = report["oos_classification"]
    q = clf_diag["prob_quantiles"]

    print("\n=== SESSION BREAKOUT H1 DATASET & CLASSIFICATION SUMMARY ===")
    print(
        f"Total bars       : {report['total_bars']} | SB candidate bars: {report['total_candidate_bars']} "
        f"(win rate={report['candidate_win_rate_all']*100:.2f}%)"
    )
    print(f"OOS span         : {report['oos_bars']} bars ({report['oos_span']['start']} -> {report['oos_span']['end']})")
    print(f"Walk-fwd folds   : {len(report['folds'])}")
    print(
        f"OOS Diagnostics  : cands={clf_diag['candidate_count']} (spaced={clf_diag['spaced_candidate_count']}), "
        f"base_win={clf_diag['base_win_rate']*100:.2f}%, Brier={clf_diag['brier_score']:.4f}, mean_p={clf_diag['mean_pred_prob']:.4f}"
    )
    print(
        f"OOS ROC-AUC      : Pure LGBM (all)={clf_diag['roc_auc_all']:.4f} | Pure LGBM (spaced)={clf_diag['roc_auc_spaced']:.4f}"
    )
    print(
        f"Prob Quantiles   : min={q['min']:.3f}, p25={q['p25']:.3f}, p50={q['p50']:.3f}, p75={q['p75']:.3f}, max={q['max']:.3f}"
    )

    unfilt = report["unfiltered_session_breakout"]
    _print_sweep("OOS THRESHOLD SWEEP - FIXED 1.0% RISK (WITH SWAP & WEEKEND GUARD)", report["fixed_threshold_sweep"], unfilt)
    _print_sweep("OOS THRESHOLD SWEEP - PROB-SCALED 0.5%-1.5% RISK (WITH SWAP & WEEKEND GUARD)", report["scaled_threshold_sweep"], unfilt)

    fx = report["selected_sb_lgbm_fixed"]
    sc_same = report["selected_sb_lgbm_scaled_same_thr"]
    sc_best = report["best_sb_lgbm_scaled"]

    print("\n=== HEAD-TO-HEAD OOS COMPARISON (SESSION BREAKOUT H1) ===")
    print(
        f"SB Pure LGBM Fixed (thr={fx['threshold']:.2f})  : trades={fx['total_trades']}, win={fx['win_rate']*100:.2f}%, "
        f"PF={fx['profit_factor']:.3f}, Exp={fx['expectancy_r']:+.4f}R, Ret={fx['total_return_pct']:+.2f}%, "
        f"MaxDD={fx['max_drawdown_pct']:.2f}%, Sharpe={fx['sharpe_daily']:+.3f}"
    )
    print(
        f"SB Pure LGBM Scaled (thr={sc_same['threshold']:.2f}) : trades={sc_same['total_trades']}, win={sc_same['win_rate']*100:.2f}%, "
        f"PF={sc_same['profit_factor']:.3f}, Exp={sc_same['expectancy_r']:+.4f}R, Ret={sc_same['total_return_pct']:+.2f}%, "
        f"MaxDD={sc_same['max_drawdown_pct']:.2f}%, Sharpe={sc_same['sharpe_daily']:+.3f}"
    )
    if sc_best["threshold"] != sc_same["threshold"]:
        print(
            f"Best Scaled SB (thr={sc_best['threshold']:.2f})      : trades={sc_best['total_trades']}, win={sc_best['win_rate']*100:.2f}%, "
            f"PF={sc_best['profit_factor']:.3f}, Exp={sc_best['expectancy_r']:+.4f}R, Ret={sc_best['total_return_pct']:+.2f}%, "
            f"MaxDD={sc_best['max_drawdown_pct']:.2f}%, Sharpe={sc_best['sharpe_daily']:+.3f}"
        )
    print(
        f"Unfiltered SB H1 (1% Fixed)    : trades={unfilt['total_trades']}, win={unfilt['win_rate']*100:.2f}%, "
        f"PF={unfilt['profit_factor']:.3f}, Exp={unfilt['expectancy_r']:+.4f}R, Ret={unfilt['total_return_pct']:+.2f}%, "
        f"MaxDD={unfilt['max_drawdown_pct']:.2f}%, Sharpe={unfilt['sharpe_daily']:+.3f}"
    )

    if config.PHASE35_REPORT_PATH.exists():
        p35 = json.loads(config.PHASE35_REPORT_PATH.read_text(encoding="utf-8"))
        p35_sc = p35.get("selected_pure_lgbm_scaled_same_thr", {})
        print("\n=== HEAD-TO-HEAD VS PHASE 3.5 TREND MODEL ===")
        print(
            f"Phase 3.5 Trend (thr={p35_sc.get('threshold', 0):.2f})     : trades={p35_sc.get('total_trades')}, "
            f"win={p35_sc.get('win_rate', 0)*100:.2f}%, PF={p35_sc.get('profit_factor')}, "
            f"Ret={p35_sc.get('total_return_pct')}%, MaxDD={p35_sc.get('max_drawdown_pct')}%, Sharpe={p35_sc.get('sharpe_daily')}"
        )
        print(
            f"Session Breakout H1 (thr={sc_same['threshold']:.2f}) : trades={sc_same['total_trades']}, "
            f"win={sc_same['win_rate']*100:.2f}%, PF={sc_same['profit_factor']}, "
            f"Ret={sc_same['total_return_pct']}%, MaxDD={sc_same['max_drawdown_pct']}%, Sharpe={sc_same['sharpe_daily']}"
        )

    _print_yearly("YEARLY OOS BREAKDOWN (UNFILTERED SB H1)", unfilt["yearly_summary"])
    _print_yearly(f"YEARLY OOS BREAKDOWN (SB PURE LGBM SCALED thr={sc_same['threshold']:.2f})", sc_same["yearly_summary"])

    print("\n=== TOP 15 META-FEATURES (FINAL SB PURE LGBM) ===")
    for item in report["top_features"]:
        print(f"  {item['feature']:<26}: {item['importance']}")

    print(f"\nSaved model  : {result['model_path']}")
    print(f"Saved report : {result['report_path']}")
    print(f"Saved trades : {result['trades_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
