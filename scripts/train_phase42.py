"""CLI entrypoint for Phase 4.2: Bag10 + Causal Temperature Scaling + Sniper Guard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import load_raw_data
from src.features import build_features
from src.labeling import create_meta_labels
from src.model import run_phase42_walk_forward
from src.primary_strategy import build_ema_meta_features, generate_ema_adx_signals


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

    meta_labels_df = create_meta_labels(
        feat_df,
        ema_primary_df["primary_side"],
        swap_per_oz_per_night=config.SWAP_USD_PER_OZ_PER_NIGHT,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )

    print("Running Phase 4.2 Bag10 + Causal Temp Scaling walk-forward training...")
    result = run_phase42_walk_forward(
        df=feat_df,
        ema_primary_df=ema_primary_df,
        meta_X=meta_X,
        meta_feature_cols=meta_feature_cols,
        meta_labels_df=meta_labels_df,
    )
    rep = result["report"]
    clf = rep["oos_classification"]
    fx = rep["selected_sniper_fixed"]
    sc = rep["selected_sniper_scaled"]

    print(
        f"Phase 4.2 OOS AUC(spaced)={clf['roc_auc_spaced']:.4f} (raw_bag10={clf['roc_auc_raw_bag10_spaced']:.4f}), "
        f"Brier={clf['brier_score']:.4f}, Final T={rep['final_temperature']:.4f}"
    )
    print(
        f"Sniper Flat1% thr=0.52: trades={fx['total_trades']}, WR={fx['win_rate']*100:.2f}%, "
        f"PF={fx['profit_factor']:.3f}, Ret={fx['total_return_pct']:+.2f}%, MaxDD={fx['max_drawdown_pct']:.2f}%, Sharpe={fx['sharpe_daily']:+.3f}"
    )
    print(
        f"Sniper Scaled thr=0.52: trades={sc['total_trades']}, WR={sc['win_rate']*100:.2f}%, "
        f"PF={sc['profit_factor']:.3f}, Ret={sc['total_return_pct']:+.2f}%, MaxDD={sc['max_drawdown_pct']:.2f}%, Sharpe={sc['sharpe_daily']:+.3f}"
    )
    print(f"Saved model  : {result['model_path']}")
    print(f"Saved report : {result['report_path']}")
    print(f"Saved trades : {result['trades_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
