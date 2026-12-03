"""Strictly causal Multi-Pair Phase 4 Walk-Forward Research & Portfolio Evaluation.

Tests the exact Phase 4 R-Weighted LightGBM architecture (zero hyperparameter tuning)
across XAUUSD, EURUSD, USDJPY, US500, and XAGUSD on local 2018-2026 H1 data.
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
from src.backtester import run_backtest
from src.data_loader import normalize_time_column
from src.features import (
    _adx,
    _atr,
    _ema,
    _macd_hist,
    _prepare_mtf_features,
    _rsi,
    _stoch_k,
    get_feature_columns,
)
from src.labeling import create_meta_labels
from src.model import _deduplicate_candidate_positions, _make_phase3_lgbm_classifier
from src.primary_strategy import generate_ema_adx_signals

SYMBOLS: tuple[str, ...] = ("XAUUSD", "EURUSD", "USDJPY", "US500", "XAGUSD")
REPORT_PATH = config.MODELS_DIR / "multipair_phase4_report.json"

SYMBOL_SPECS: dict[str, dict[str, Any]] = {
    "XAUUSD": {
        "point_value": 0.01,
        "min_spread": 0.20,
        "slip_per_side": 0.10,
        "swap_night": 0.15,
        "min_lot_units": 1.0,  # 0.01 lot * 100 oz
        "usd_quote": True,
    },
    "EURUSD": {
        "point_value": 1e-5,
        "min_spread": 0.00012,
        "slip_per_side": 0.00003,
        "swap_night": 0.00006,
        "min_lot_units": 1000.0,  # 0.01 lot * 100,000
        "usd_quote": True,
    },
    "USDJPY": {
        "point_value": 0.001,
        "min_spread": 0.014,
        "slip_per_side": 0.003,
        "swap_night": 0.008,
        "min_lot_units": 1000.0,  # 0.01 lot * 100,000 -> PnL JPY converted by / price
        "usd_quote": False,
    },
    "US500": {
        "point_value": 0.01,
        "min_spread": 0.60,
        "slip_per_side": 0.20,
        "swap_night": 0.45,
        "min_lot_units": 0.1,  # 0.1 min lot * 1.0 contract
        "usd_quote": True,
    },
    "XAGUSD": {
        "point_value": 0.001,
        "min_spread": 0.025,
        "slip_per_side": 0.005,
        "swap_night": 0.004,
        "min_lot_units": 50.0,  # 0.01 lot * 5,000 oz
        "usd_quote": True,
    },
}


def load_all_h1() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for sym in SYMBOLS:
        path = config.DATA_RAW_DIR / f"{sym}_H1.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing parquet: {path}")
        out[sym] = normalize_time_column(pd.read_parquet(path), "time")
    return out


def _resample_ohlcv(h1_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    df = h1_df.set_index("time")
    agg = df.resample(rule, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "tick_volume": "sum",
            "spread": "median",
        }
    )
    agg = agg.dropna(subset=["open", "high", "low", "close"]).reset_index()
    return agg


def build_symbol_features(
    target_sym: str,
    all_h1: dict[str, pd.DataFrame],
    drop_na: bool = True,
) -> pd.DataFrame:
    """Build strictly causal H1 + resampled H4/D1 + peer intermarket features for any symbol."""
    h1 = all_h1[target_sym].copy()
    close = h1["close"].astype(float)
    open_ = h1["open"].astype(float)
    high = h1["high"].astype(float)
    low = h1["low"].astype(float)
    tick_vol = h1["tick_volume"].astype(float)

    atr_14 = _atr(h1, period=config.ATR_PERIOD)
    ret_1 = np.log(close / close.shift(1))

    feat = pd.DataFrame(
        {
            "time": h1["time"],
            "close_time": (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": tick_vol,
            "spread": h1["spread"].astype(float),
            "atr_14": atr_14,
            "ret_1": ret_1,
            "ret_3": np.log(close / close.shift(3)),
            "ret_6": np.log(close / close.shift(6)),
            "ret_12": np.log(close / close.shift(12)),
            "ret_24": np.log(close / close.shift(24)),
            "ret_48": np.log(close / close.shift(48)),
            "rsi_14": _rsi(close, 14),
            "macd_hist_norm": _macd_hist(close) / (atr_14 + 1e-12),
            "stoch_k_14": _stoch_k(h1, 14),
        }
    )

    bar_range = high - low + 1e-12
    vol_12 = ret_1.rolling(12, min_periods=12).std()
    vol_24 = ret_1.rolling(24, min_periods=24).std()
    vol_72 = ret_1.rolling(72, min_periods=72).std()
    body_top = np.maximum(open_, close)
    body_bot = np.minimum(open_, close)

    feat["atr_pct"] = atr_14 / (close + 1e-12)
    feat["vol_24"] = vol_24
    feat["vol_ratio"] = vol_12 / (vol_72 + 1e-9)
    feat["body_ratio"] = (close - open_) / bar_range
    feat["upper_wick_ratio"] = (high - body_top) / bar_range
    feat["lower_wick_ratio"] = (body_bot - low) / bar_range
    feat["close_pos_in_bar"] = (close - low) / bar_range
    feat["rel_tick_vol"] = tick_vol / (tick_vol.rolling(24, min_periods=24).mean() + 1e-9)

    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    ema200 = _ema(close, 200)
    high_24 = high.rolling(24, min_periods=24).max()
    low_24 = low.rolling(24, min_periods=24).min()
    high_72 = high.rolling(72, min_periods=72).max()
    low_72 = low.rolling(72, min_periods=72).min()

    feat["close_vs_ema20_atr"] = (close - ema20) / (atr_14 + 1e-12)
    feat["close_vs_ema50_atr"] = (close - ema50) / (atr_14 + 1e-12)
    feat["close_vs_ema200_atr"] = (close - ema200) / (atr_14 + 1e-12)
    feat["ema20_vs_ema50_atr"] = (ema20 - ema50) / (atr_14 + 1e-12)
    feat["dist_high24_atr"] = (high_24 - close) / (atr_14 + 1e-12)
    feat["dist_low24_atr"] = (close - low_24) / (atr_14 + 1e-12)
    feat["dist_high72_atr"] = (high_72 - close) / (atr_14 + 1e-12)
    feat["dist_low72_atr"] = (close - low_72) / (atr_14 + 1e-12)
    feat["adx_14"] = _adx(h1, 14)

    # Strictly causal resampled H4 & D1 from target H1
    h4_raw = _resample_ohlcv(h1, "4h")
    d1_raw = _resample_ohlcv(h1, "1D")
    h4_feat = _prepare_mtf_features(h4_raw, "h4", bar_hours=4, ret_lag=3, include_adx=True)
    d1_feat = _prepare_mtf_features(d1_raw, "d1", bar_hours=24, ret_lag=5, include_adx=False)

    feat = pd.merge_asof(feat.sort_values("close_time"), h4_feat, on="close_time", direction="backward")
    feat = pd.merge_asof(feat.sort_values("close_time"), d1_feat, on="close_time", direction="backward")
    feat = feat.sort_values("time").reset_index(drop=True)

    hour = feat["time"].dt.hour
    dow = feat["time"].dt.day_of_week
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    feat["is_asia"] = ((hour >= 0) & (hour <= 6)).astype(float)
    feat["is_london"] = ((hour >= 7) & (hour <= 15)).astype(float)
    feat["is_ny"] = ((hour >= 12) & (hour <= 20)).astype(float)
    feat["is_overlap"] = ((hour >= 12) & (hour <= 15)).astype(float)

    # Causal intermarket features from the 4 peer instruments
    peers = [s for s in SYMBOLS if s != target_sym]
    for idx, sym in enumerate(peers):
        p_df = all_h1[sym]
        pc = p_df["close"].astype(float)
        peer_tbl = pd.DataFrame(
            {
                "time": p_df["time"],
                f"peer_{idx}_ret_1": np.log(pc / pc.shift(1)),
                f"peer_{idx}_ret_6": np.log(pc / pc.shift(6)),
                f"peer_{idx}_ret_24": np.log(pc / pc.shift(24)),
            }
        ).sort_values("time")
        feat = pd.merge_asof(
            feat,
            peer_tbl,
            on="time",
            direction="backward",
            tolerance=pd.Timedelta(hours=72),
        )
        rcols = [f"peer_{idx}_ret_1", f"peer_{idx}_ret_6", f"peer_{idx}_ret_24"]
        feat[rcols] = feat[rcols].ffill(limit=12)
        feat[f"corr_peer_{idx}_48"] = (
            feat["ret_1"].rolling(48, min_periods=24).corr(feat[f"peer_{idx}_ret_1"]).fillna(0.0)
        )
        feat = feat.drop(columns=[f"peer_{idx}_ret_1"])

    feat = feat.drop(columns=["close_time"])
    if drop_na:
        feature_cols = get_feature_columns(feat)
        feat = feat.dropna(subset=feature_cols + ["atr_14"]).reset_index(drop=True)
    return feat


def build_generic_meta_features(
    df: pd.DataFrame,
    primary_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal side-aligned + regime meta-features matching Phase 4."""
    side = primary_df["primary_side"].astype(float)
    meta = pd.DataFrame(
        {
            "side": side,
            "aligned_d1_trend": side * df["d1_ema_diff_atr"],
            "aligned_d1_close_ema50": side * df["d1_close_vs_ema50_atr"],
            "aligned_d1_ret_5": side * df["d1_ret_5"],
            "aligned_h4_trend": side * df["h4_ema_diff_atr"],
            "aligned_h4_close_ema50": side * df["h4_close_vs_ema50_atr"],
            "aligned_h4_ret_3": side * df["h4_ret_3"],
            "aligned_h1_trend": side * df["ema20_vs_ema50_atr"],
            "aligned_h1_close_ema20": side * df["close_vs_ema20_atr"],
            "aligned_h1_close_ema50": side * df["close_vs_ema50_atr"],
            "aligned_h1_close_ema200": side * df["close_vs_ema200_atr"],
            "aligned_h1_ret_6": side * df["ret_6"],
            "aligned_h1_ret_24": side * df["ret_24"],
            "aligned_rsi_14": side * (df["rsi_14"] - 50.0),
            "aligned_macd_hist": side * df["macd_hist_norm"],
            "aligned_body_ratio": side * df["body_ratio"],
            "aligned_peer_0_ret_6": side * df["peer_0_ret_6"],
            "aligned_peer_0_ret_24": side * df["peer_0_ret_24"],
            "aligned_peer_1_ret_6": side * df["peer_1_ret_6"],
            "aligned_peer_1_ret_24": side * df["peer_1_ret_24"],
            "aligned_peer_2_ret_6": side * df["peer_2_ret_6"],
            "aligned_peer_2_ret_24": side * df["peer_2_ret_24"],
            "aligned_peer_3_ret_6": side * df["peer_3_ret_6"],
            "aligned_peer_3_ret_24": side * df["peer_3_ret_24"],
            "efficiency_ratio_24": primary_df["efficiency_ratio_24"],
            "efficiency_ratio_72": primary_df["efficiency_ratio_72"],
            "atr_zscore_100": primary_df["atr_zscore_100"],
            "trend_age_h1": primary_df["trend_age_h1"],
            "atr_pct": df["atr_pct"],
            "vol_ratio": df["vol_ratio"],
            "adx_14": df["adx_14"],
            "h4_adx_14": df["h4_adx_14"],
            "rel_tick_vol": df["rel_tick_vol"],
            "hour_sin": df["hour_sin"],
            "hour_cos": df["hour_cos"],
            "is_london": df["is_london"],
            "is_ny": df["is_ny"],
            "is_overlap": df["is_overlap"],
            "corr_peer_0_48": df["corr_peer_0_48"],
            "corr_peer_1_48": df["corr_peer_1_48"],
            "corr_peer_2_48": df["corr_peer_2_48"],
            "corr_peer_3_48": df["corr_peer_3_48"],
        },
        index=df.index,
    )
    return meta, list(meta.columns)


def verify_multipair_causality(all_h1: dict[str, pd.DataFrame]) -> None:
    """Verify strict causality for EURUSD & USDJPY across all H1/H4/D1/peer features."""
    for sym in ("EURUSD", "USDJPY"):
        base_h1 = {k: v.copy() for k, v in all_h1.items()}
        t_cut = base_h1[sym]["time"].iloc[-1001]
        cut_close = pd.Timestamp(t_cut) + pd.Timedelta(hours=1)

        base_feat = build_symbol_features(sym, base_h1, drop_na=False)
        pert_h1 = {}
        for k, df in base_h1.items():
            p = df.copy()
            after = (p["time"] + pd.Timedelta(hours=1)) > cut_close
            p.loc[after, ["open", "high", "low", "close"]] *= 1.35
            pert_h1[k] = p
        pert_feat = build_symbol_features(sym, pert_h1, drop_na=False)

        pre_mask = base_feat["time"] <= t_cut
        cols = get_feature_columns(base_feat) + ["atr_14"]
        for col in cols:
            a = base_feat.loc[pre_mask, col].to_numpy(dtype=float)
            b = pert_feat.loc[pre_mask, col].to_numpy(dtype=float)
            if not np.allclose(a, b, equal_nan=True, atol=1e-12, rtol=1e-12):
                raise AssertionError(f"[{sym}] Causality leak in '{col}'!")
    print("Multi-pair causality check PASSED on EURUSD and USDJPY.")


def run_symbol_walkforward(
    sym: str,
    all_h1: dict[str, pd.DataFrame],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run exact Phase 4 R-weighted LightGBM walk-forward on one symbol."""
    t0 = time.perf_counter()
    sp = SYMBOL_SPECS[sym]

    feat_df = build_symbol_features(sym, all_h1, drop_na=True)
    primary_df = generate_ema_adx_signals(feat_df)
    meta_X, meta_cols = build_generic_meta_features(feat_df, primary_df)

    valid = meta_X[meta_cols].notna().all(axis=1)
    feat_df = feat_df.loc[valid].reset_index(drop=True)
    primary_df = primary_df.loc[valid].reset_index(drop=True)
    meta_X = meta_X.loc[valid, meta_cols].reset_index(drop=True)

    meta_labels = create_meta_labels(
        feat_df,
        primary_df["primary_side"],
        horizon=config.HORIZON_BARS,
        tp_mult=config.TP_ATR_MULT,
        sl_mult=config.SL_ATR_MULT,
        min_spread_usd=sp["min_spread"],
        slippage_per_side=sp["slip_per_side"],
        point_value=sp["point_value"],
        swap_per_oz_per_night=sp["swap_night"],
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )

    cand_mask = (primary_df["primary_side"] != 0) & meta_labels["meta_label"].notna()
    cand_bars = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bars].reset_index(drop=True)
    y_cand = meta_labels["meta_label"].iloc[cand_bars].astype(int).to_numpy()
    r_cand = meta_labels["meta_r_mult"].iloc[cand_bars].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(feat_df)
    times = feat_df["time"]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    cur_start = times.iloc[0] + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)

    oos_bars_list, oos_cand_probs, oos_cand_y, oos_cand_bars = [], [], [], []
    oos_p_win_full = np.zeros(n_total, dtype=float)

    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy())
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        t_first, t_last = int(fold_bars[0]), int(fold_bars[-1])
        elig_pos = np.flatnonzero(cand_bars < (t_first - config.EMBARGO_BARS))
        spaced_rel = _deduplicate_candidate_positions(cand_bars[elig_pos], min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)
        spaced_pos = elig_pos[spaced_rel] if len(elig_pos[spaced_rel]) >= 160 else elig_pos

        n_sp = len(spaced_pos)
        val_c = max(80, int(n_sp * config.VAL_FRACTION)) if n_sp - max(80, int(n_sp * config.VAL_FRACTION)) >= 80 else max(40, n_sp // 5)
        val_pos = spaced_pos[-val_c:]
        tr_pos = spaced_pos[cand_bars[spaced_pos] < (int(cand_bars[val_pos[0]]) - config.EMBARGO_BARS)]

        clf = _make_phase3_lgbm_classifier()
        clf.fit(
            X_cand.iloc[tr_pos],
            y_cand[tr_pos],
            sample_weight=weights[tr_pos],
            eval_X=X_cand.iloc[val_pos],
            eval_y=y_cand[val_pos],
            eval_sample_weight=[weights[val_pos]],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        cand_pos = np.flatnonzero((cand_bars >= t_first) & (cand_bars <= t_last))
        if len(cand_pos) > 0:
            p_win = np.clip(clf.predict_proba(X_cand.iloc[cand_pos])[:, 1], 1e-6, 1.0 - 1e-6)
            fc_bars = cand_bars[cand_pos]
            oos_p_win_full[fc_bars] = p_win
            oos_cand_probs.append(p_win)
            oos_cand_y.append(y_cand[cand_pos])
            oos_cand_bars.append(fc_bars)

        oos_bars_list.append(fold_bars)
        cur_start = cur_end

    cat_bars = np.concatenate(oos_bars_list)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_probs = np.concatenate(oos_cand_probs)
    cat_y = np.concatenate(oos_cand_y)
    cat_cbars = np.concatenate(oos_cand_bars)
    sp_rel = _deduplicate_candidate_positions(cat_cbars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)

    roc_all = float(roc_auc_score(cat_y, cat_probs))
    roc_sp = float(roc_auc_score(cat_y[sp_rel], cat_probs[sp_rel]))
    brier = float(brier_score_loss(cat_y, cat_probs))

    raw_probs = np.zeros((len(oos_df), 3), dtype=float)
    raw_probs[oos_sides == 1, 1] = 1.0
    raw_probs[oos_sides == -1, 2] = 1.0
    raw_probs[oos_sides == 0, 0] = 1.0

    meta_probs = np.zeros((len(oos_df), 3), dtype=float)
    meta_probs[oos_sides == 1, 1] = oos_p_win[oos_sides == 1]
    meta_probs[oos_sides == -1, 2] = oos_p_win[oos_sides == -1]
    meta_probs[oos_sides == 0, 0] = 1.0

    next_hr = (oos_df["time"] + pd.Timedelta(hours=1)).dt.hour.to_numpy()
    nonasia_probs = meta_probs.copy()
    asia_rows = next_hr < 7
    nonasia_probs[asia_rows, 1] = 0.0
    nonasia_probs[asia_rows, 2] = 0.0
    nonasia_probs[asia_rows, 0] = 1.0

    bt_kw = dict(
        min_spread_usd=sp["min_spread"],
        slippage_per_side=sp["slip_per_side"],
        point_value=sp["point_value"],
        max_leverage=50.0,
        swap_per_oz_per_night=sp["swap_night"],
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )

    bt_unf = run_backtest(oos_df, raw_probs, threshold=0.50, prob_sizing=False, **bt_kw)
    bt_50 = run_backtest(oos_df, meta_probs, threshold=0.50, prob_sizing=True, **bt_kw)
    bt_52 = run_backtest(oos_df, meta_probs, threshold=0.52, prob_sizing=True, **bt_kw)
    bt_50_na = run_backtest(oos_df, nonasia_probs, threshold=0.50, prob_sizing=True, **bt_kw)
    bt_52_na = run_backtest(oos_df, nonasia_probs, threshold=0.52, prob_sizing=True, **bt_kw)

    # Compute exact min-lot USD SL & PnL per trade for 0.50 OOS ledger
    t50 = bt_50.trades_df.copy()
    if not t50.empty:
        t50["symbol"] = sym
        sl_price_dist = config.SL_ATR_MULT * t50["atr_14"].astype(float)
        if sp["usd_quote"]:
            t50["sl_min_lot_usd"] = sl_price_dist * sp["min_lot_units"]
            t50["pnl_min_lot_usd"] = t50["r_multiple"].astype(float) * t50["sl_min_lot_usd"]
            t50["margin_min_lot_usd"] = (t50["entry_price"].astype(float) * sp["min_lot_units"]) / 500.0
        else:
            t50["sl_min_lot_usd"] = (sl_price_dist * sp["min_lot_units"]) / t50["entry_price"].astype(float)
            t50["pnl_min_lot_usd"] = (t50["r_multiple"].astype(float) * sl_price_dist * sp["min_lot_units"]) / t50["exit_price"].astype(float)
            t50["margin_min_lot_usd"] = sp["min_lot_units"] / 500.0

    # Daily equity returns from bt_50 equity curve
    eq_c = bt_50.equity_curve.copy()
    eq_c["time"] = pd.to_datetime(eq_c["time"], utc=True)
    daily_eq = eq_c.set_index("time")["equity"].resample("1D").last().ffill()
    daily_ret = daily_eq.pct_change().dropna().rename(sym)

    med_sl_min_lot = float(t50["sl_min_lot_usd"].median()) if not t50.empty else 0.0
    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "symbol": sym,
        "bars_total": int(n_total),
        "oos_span": f"{oos_df['time'].iloc[0].strftime('%Y-%m-%d')} -> {oos_df['time'].iloc[-1].strftime('%Y-%m-%d')}",
        "roc_auc_all": round(roc_all, 4),
        "roc_auc_spaced": round(roc_sp, 4),
        "brier": round(brier, 4),
        "med_sl_min_lot_usd": round(med_sl_min_lot, 2),
        "unfiltered": bt_unf.summary,
        "at_050": bt_50.summary,
        "at_052": bt_52.summary,
        "nonasia_050": bt_50_na.summary,
        "nonasia_052": bt_52_na.summary,
        "elapsed_sec": elapsed,
    }
    return summary, t50, daily_ret.to_frame()


def sim_prop_portfolio(
    trades_by_sym: dict[str, pd.DataFrame],
    symbols: list[str],
    min_conf: float = 0.50,
    non_asia: bool = False,
) -> dict[str, Any]:
    """Simulate a $10,000 multi-pair portfolio allocating 1% risk per active trade across selected symbols."""
    frames = [trades_by_sym[s] for s in symbols if not trades_by_sym[s].empty]
    if not frames:
        return {"symbols": symbols, "trades": 0, "final_equity": 10000.0, "ret_pct": 0.0, "max_dd": 0.0, "sharpe": 0.0, "green_months_pct": 0.0}

    comb = pd.concat(frames, ignore_index=True)
    comb["entry_dt"] = pd.to_datetime(comb["entry_time"], utc=True)
    comb["exit_dt"] = pd.to_datetime(comb["exit_time"], utc=True)
    comb = comb[comb["confidence"] >= min_conf]
    if non_asia:
        comb = comb[comb["entry_dt"].dt.hour >= 7]
    comb = comb.sort_values("exit_dt").reset_index(drop=True)
    if comb.empty:
        return {"symbols": symbols, "trades": 0, "final_equity": 10000.0, "ret_pct": 0.0, "max_dd": 0.0, "sharpe": 0.0, "green_months_pct": 0.0}

    eq = 10_000.0
    peak = eq
    max_dd = 0.0
    gw, gl, wins = 0.0, 0.0, 0
    eq_times = [comb["exit_dt"].iloc[0] - pd.Timedelta(hours=1)]
    eq_vals = [eq]
    pnls = []

    for _, r in comb.iterrows():
        rp = float(r["risk_pct_used"]) / 100.0
        pnl = eq * rp * float(r["r_multiple"])
        eq = max(0.0, eq + pnl)
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0)
        pnls.append(pnl)
        if pnl > 0:
            wins += 1
            gw += pnl
        else:
            gl += abs(pnl)
        eq_times.append(r["exit_dt"])
        eq_vals.append(eq)

    comb["sim_pnl"] = pnls
    comb["ym"] = comb["exit_dt"].dt.strftime("%Y-%m")
    m_pnls = comb.groupby("ym")["sim_pnl"].sum()
    green_m = float((m_pnls > 0).mean() * 100.0) if len(m_pnls) else 0.0

    eq_s = pd.Series(eq_vals, index=eq_times)
    dret = eq_s.resample("1D").last().ffill().pct_change().dropna()
    sharpe = float((dret.mean() / dret.std()) * np.sqrt(252.0)) if len(dret) > 2 and dret.std() > 1e-12 else 0.0
    pf = gw / gl if gl > 0 else 99.0

    return {
        "symbols": symbols,
        "trades": int(len(comb)),
        "win_rate": round(wins / len(comb), 4),
        "profit_factor": round(pf, 3),
        "final_equity": round(eq, 2),
        "ret_pct": round((eq / 10_000.0 - 1.0) * 100.0, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe_daily": round(sharpe, 3),
        "green_months_pct": round(green_m, 1),
    }


def sim_100_std_portfolio(
    trades_by_sym: dict[str, pd.DataFrame],
    symbols: list[str],
    start_year: int,
    min_conf: float = 0.50,
    non_asia: bool = False,
    max_sl_pct: float | None = 0.25,
    lev: float = 500.0,
) -> dict[str, Any]:
    """Simulate a real $100 Standard Account trading selected pairs at broker min-lot."""
    frames = [trades_by_sym[s] for s in symbols if not trades_by_sym[s].empty]
    if not frames:
        return {"final_eq": 100.0, "min_eq": 100.0, "max_dd": 0.0, "tr": 0, "sk": 0, "mc": False}

    comb = pd.concat(frames, ignore_index=True)
    comb["entry_dt"] = pd.to_datetime(comb["entry_time"], utc=True)
    comb["exit_dt"] = pd.to_datetime(comb["exit_time"], utc=True)
    comb = comb[(comb["entry_dt"].dt.year >= start_year) & (comb["confidence"] >= min_conf)]
    if non_asia:
        comb = comb[comb["entry_dt"].dt.hour >= 7]
    comb = comb.sort_values("exit_dt").reset_index(drop=True)

    eq, peak, min_eq, max_dd = 100.0, 100.0, 100.0, 0.0
    tr, sk, wins, mc = 0, 0, 0, False
    for _, r in comb.iterrows():
        sl_usd = float(r["sl_min_lot_usd"])
        if max_sl_pct is not None and sl_usd > eq * max_sl_pct:
            sk += 1
            continue
        margin = float(r["margin_min_lot_usd"])
        if eq < margin * 1.1:
            mc = True
            break
        pnl = float(r["pnl_min_lot_usd"])
        eq += pnl
        tr += 1
        if pnl > 0:
            wins += 1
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
        "wr": round(wins / tr * 100.0, 1) if tr else 0.0,
        "mc": mc,
    }


def main() -> int:
    print("Loading 5 H1 Parquet datasets...")
    all_h1 = load_all_h1()
    verify_multipair_causality(all_h1)

    summaries: list[dict[str, Any]] = []
    trades_by_sym: dict[str, pd.DataFrame] = {}
    daily_rets: list[pd.DataFrame] = []

    for sym in SYMBOLS:
        print(f"Running Phase 4 Walk-Forward on {sym}...")
        sm, t50, dret = run_symbol_walkforward(sym, all_h1)
        summaries.append(sm)
        trades_by_sym[sym] = t50
        daily_rets.append(dret)
        s50, s52 = sm["at_050"], sm["at_052"]
        print(
            f"  {sym:<7s} ({sm['elapsed_sec']}s) | AUC={sm['roc_auc_spaced']:.4f} | "
            f"thr=0.50: {s50['total_trades']:>3}tr WR={s50['win_rate']*100:>4.1f}% PF={s50['profit_factor']:.3f} Ret={s50['total_return_pct']:>+6.2f}% DD={s50['max_drawdown_pct']:>5.2f}% Sh={s50['sharpe_daily']:>+.3f} | "
            f"thr=0.52: {s52['total_trades']:>3}tr PF={s52['profit_factor']:.3f} Sh={s52['sharpe_daily']:>+.3f} | MedSL(min_lot)=${sm['med_sl_min_lot_usd']:.2f}"
        )

    print("\n=== PER-SYMBOL SUMMARY (Phase 4 Unchanged, OOS 2021-2026, Full Standard Friction) ===")
    hdr = f"{'Symbol':<7} | {'Unf PF':>6} | {'0.50 Tr':>7} | {'0.50 WR':>7} | {'0.50 PF':>7} | {'0.50 Ret':>8} | {'0.50 DD':>7} | {'0.50 Sh':>7} | {'0.52 PF':>7} | {'MedSL$':>6} | {'AUC':>6}"
    print(hdr)
    print("-" * len(hdr))
    for s in summaries:
        a, u, b = s["at_050"], s["unfiltered"], s["at_052"]
        print(
            f"{s['symbol']:<7} | {u['profit_factor']:>6.3f} | {a['total_trades']:>7} | {a['win_rate']*100:>6.1f}% | "
            f"{a['profit_factor']:>7.3f} | {a['total_return_pct']:>+7.2f}% | {a['max_drawdown_pct']:>6.2f}% | "
            f"{a['sharpe_daily']:>+7.3f} | {b['profit_factor']:>7.3f} | ${s['med_sl_min_lot_usd']:>5.2f} | {s['roc_auc_spaced']:>6.4f}"
        )

    print("\n=== NON-ASIA (07-23 UTC) PER-SYMBOL AT thr=0.50 / 0.52 ===")
    for s in summaries:
        na50, na52 = s["nonasia_050"], s["nonasia_052"]
        print(
            f"  {s['symbol']:<7} | NA-0.50: {na50['total_trades']:>3}tr PF={na50['profit_factor']:.3f} Ret={na50['total_return_pct']:>+6.2f}% Sh={na50['sharpe_daily']:>+.3f} | "
            f"NA-0.52: {na52['total_trades']:>3}tr PF={na52['profit_factor']:.3f} Ret={na52['total_return_pct']:>+6.2f}% Sh={na52['sharpe_daily']:>+.3f}"
        )

    corr_df = pd.concat(daily_rets, axis=1).corr().round(3)
    print("\n=== OOS DAILY RETURN CORRELATION MATRIX (thr=0.50) ===")
    print(corr_df.to_string())

    # Identify positive OOS pairs
    winners = [s["symbol"] for s in summaries if s["at_050"]["profit_factor"] >= 1.08 and s["at_050"]["sharpe_daily"] > 0.20]
    fx_idx_winners = [sym for sym in winners if sym in ("EURUSD", "USDJPY", "US500")]
    if not winners:
        winners = ["XAUUSD"]

    print("\n=== COMBINED PROPORTIONAL PORTFOLIO ($10,000) vs XAUUSD ALONE ===")
    portfolios = [
        ("XAUUSD Only (0.50)", ["XAUUSD"], 0.50, False),
        ("XAUUSD Non-Asia (0.52)", ["XAUUSD"], 0.52, True),
        (f"Winners Portfolio {winners} (0.50)", winners, 0.50, False),
        (f"Winners Non-Asia {winners} (0.50)", winners, 0.50, True),
        ("All 5 Pairs (0.50)", list(SYMBOLS), 0.50, False),
    ]
    if fx_idx_winners:
        portfolios.append((f"FX/Idx Winners {fx_idx_winners} (0.50)", fx_idx_winners, 0.50, False))

    port_results = []
    for label, syms, mc_thr, na in portfolios:
        pr = sim_prop_portfolio(trades_by_sym, syms, min_conf=mc_thr, non_asia=na)
        pr["label"] = label
        port_results.append(pr)
        print(
            f"  {label:<42s} | Tr:{pr['trades']:>4} | WR:{pr.get('win_rate',0)*100:>4.1f}% | PF:{pr.get('profit_factor',0):.3f} | "
            f"Ret:{pr['ret_pct']:>+7.2f}% | DD:{pr['max_dd_pct']:>5.2f}% | Sh:{pr['sharpe_daily']:>+.3f} | GreenM:{pr['green_months_pct']:>4.1f}%"
        )

    print("\n=== $100 STANDARD ACCOUNT PORTFOLIO (Min-Lot Broker, Lev 1:500) ===")
    std_tests = [
        ("XAUUSD Non-Asia 0.52 (Cap25%)", ["XAUUSD"], 0.52, True, 0.25),
        (f"Winners {winners} 0.50 (Cap25%)", winners, 0.50, False, 0.25),
        (f"Winners {winners} NonAsia 0.50 (Cap25%)", winners, 0.50, True, 0.25),
    ]
    if fx_idx_winners:
        std_tests.append((f"FX/Idx {fx_idx_winners} 0.50 (NoCap)", fx_idx_winners, 0.50, False, None))
        std_tests.append((f"FX/Idx {fx_idx_winners} 0.50 (Cap15%)", fx_idx_winners, 0.50, False, 0.15))

    std_results = {}
    for label, syms, mc_thr, na, cap in std_tests:
        yr_out = {}
        row_s = []
        for yr in (2024, 2025, 2026):
            sr = sim_100_std_portfolio(trades_by_sym, syms, start_year=yr, min_conf=mc_thr, non_asia=na, max_sl_pct=cap)
            yr_out[str(yr)] = sr
            row_s.append(f"{yr}->${sr['final_eq']:>7.2f}(tr={sr['tr']},sk={sr['sk']},DD={sr['max_dd']:>4.1f}%{' MC' if sr['mc'] else ''})")
        std_results[label] = yr_out
        print(f"  {label:<38s} | " + " | ".join(row_s))

    REPORT_PATH.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "symbol_summaries": summaries,
                "daily_return_correlation": corr_df.to_dict(),
                "proportional_portfolios": port_results,
                "std100_portfolios": std_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Multi-Pair report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
