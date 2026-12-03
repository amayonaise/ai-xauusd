"""Strictly causal local walk-forward Phase 5 research:
ATR Trailing Stop + PDH/PDL Liquidity + IEF/TLT Macro Bonds + 3-Model Ensemble.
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.backtester import BacktestResult, _compute_summary
from src.data_loader import load_raw_data, normalize_time_column
from src.features import build_features
from src.model import _deduplicate_candidate_positions, _make_phase3_lgbm_classifier
from src.primary_strategy import build_ema_meta_features, generate_ema_adx_signals
from scripts.train_phase4_macro_bonds import (
    _attach_bond_macro_features,
    _ensure_bond_datasets,
)

THR_GRID = [0.46, 0.48, 0.50, 0.52, 0.54, 0.56]
PHASE5_REPORT_PATH = config.MODELS_DIR / "phase5_research_report.json"
PHASE5_BEST_TRADES_PATH = config.MODELS_DIR / "phase5_best_oos_trades.csv"


def _prepare_pdhl_frame(xau_d1: pd.DataFrame) -> pd.DataFrame:
    d1 = normalize_time_column(xau_d1, "time")
    high = d1["high"].astype(float)
    low = d1["low"].astype(float)
    close = d1["close"].astype(float)
    return (
        pd.DataFrame(
            {
                "close_time": (d1["time"] + pd.Timedelta(hours=24)).astype("datetime64[ns, UTC]"),
                "pdh_tmp": high,
                "pdl_tmp": low,
                "pdc_tmp": close,
                "pwh_tmp": high.rolling(5, min_periods=5).max(),
                "pwl_tmp": low.rolling(5, min_periods=5).min(),
            }
        )
        .sort_values("close_time")
        .reset_index(drop=True)
    )


def _attach_pdhl_features(
    feat_df: pd.DataFrame,
    xau_d1: pd.DataFrame,
    primary_df: pd.DataFrame,
    base_meta_X: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Attach strictly causal completed-day PDH/PDL/PDC and 5D PWH/PWL liquidity features."""
    h1_probe = pd.DataFrame(
        {
            "close_time": (feat_df["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]"),
            "orig_idx": feat_df.index,
        }
    ).sort_values("close_time")
    d1_ctx = _prepare_pdhl_frame(xau_d1)
    merged = (
        pd.merge_asof(h1_probe, d1_ctx, on="close_time", direction="backward")
        .sort_values("orig_idx")
        .reset_index(drop=True)
    )

    close = feat_df["close"].astype(float).reset_index(drop=True)
    atr = feat_df["atr_14"].astype(float).reset_index(drop=True)
    side = primary_df["primary_side"].astype(float).reset_index(drop=True)

    pdh = merged["pdh_tmp"].astype(float)
    pdl = merged["pdl_tmp"].astype(float)
    pdc = merged["pdc_tmp"].astype(float)
    pwh = merged["pwh_tmp"].astype(float)
    pwl = merged["pwl_tmp"].astype(float)
    pd_range = (pdh - pdl).clip(lower=1e-6)

    pdhl_df = pd.DataFrame(
        {
            "aligned_room_pdhl_atr": np.where(
                side >= 0.0,
                (pdh - close) / (atr + 1e-12),
                (close - pdl) / (atr + 1e-12),
            ),
            "aligned_break_pdhl_atr": np.where(
                side >= 0.0,
                (close - pdl) / (atr + 1e-12),
                (pdh - close) / (atr + 1e-12),
            ),
            "aligned_close_vs_pdc_atr": side * (close - pdc) / (atr + 1e-12),
            "pd_range_atr": pd_range / (atr + 1e-12),
            "aligned_break_pwhl_atr": np.where(
                side >= 0.0,
                (close - pwh) / (atr + 1e-12),
                (pwl - close) / (atr + 1e-12),
            ),
            "pos_in_pd_range": (close - pdl) / pd_range,
        },
        index=feat_df.index,
    )
    cols = list(pdhl_df.columns)
    combined = pd.concat([base_meta_X, pdhl_df], axis=1)
    return combined, cols


def verify_phase5_causality(
    feat_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    base_meta_X: pd.DataFrame,
    xau_d1: pd.DataFrame,
    bond_h1: dict[str, pd.DataFrame],
) -> None:
    """Assert zero future leakage on PDH/PDL and IEF/TLT features when future bars mutate."""
    t_cut = feat_df["time"].iloc[len(feat_df) // 2]
    cut_close = pd.Timestamp(t_cut) + pd.Timedelta(hours=1)

    with_pd, pd_cols = _attach_pdhl_features(feat_df, xau_d1, primary_df, base_meta_X)
    full_X, bond_cols = _attach_bond_macro_features(feat_df, primary_df, with_pd, bond_h1)
    all_new_cols = pd_cols + bond_cols

    d1_pert = xau_d1.copy()
    d1_close = pd.to_datetime(d1_pert["time"], utc=True) + pd.Timedelta(hours=24)
    d1_pert.loc[d1_close > cut_close, ["open", "high", "low", "close"]] *= 1.45

    bonds_pert: dict[str, pd.DataFrame] = {}
    for sym, bdf in bond_h1.items():
        p = bdf.copy()
        b_close = pd.to_datetime(p["time"], utc=True) + pd.Timedelta(hours=1)
        p.loc[b_close > cut_close, ["open", "high", "low", "close"]] *= 1.45
        bonds_pert[sym] = p

    pert_pd, _ = _attach_pdhl_features(feat_df, d1_pert, primary_df, base_meta_X)
    pert_X, _ = _attach_bond_macro_features(feat_df, primary_df, pert_pd, bonds_pert)

    mask = feat_df["time"] <= t_cut
    for col in all_new_cols:
        a = full_X.loc[mask, col].to_numpy(dtype=float)
        b = pert_X.loc[mask, col].to_numpy(dtype=float)
        if not np.allclose(a, b, equal_nan=True, atol=1e-12, rtol=1e-12):
            raise AssertionError(f"Causality check FAILED on Phase 5 column '{col}'!")
    print(f"Phase 5 causality check PASSED across {len(all_new_cols)} new PDHL + IEF/TLT columns.")


def create_trailing_meta_labels(
    df: pd.DataFrame,
    primary_side: pd.Series | np.ndarray,
    horizon: int,
    tp_mult: float,
    sl_mult: float,
    trail_activate_atr: float | None = None,
    trail_dist_atr: float | None = None,
    min_spread_usd: float = config.MIN_SPREAD_USD,
    slippage_per_side: float = config.SLIPPAGE_USD_PER_SIDE,
    point_value: float = config.POINT_VALUE,
    swap_per_oz_per_night: float = config.SWAP_USD_PER_OZ_PER_NIGHT,
    close_before_weekend: bool = config.CLOSE_BEFORE_WEEKEND,
    friday_cutoff_utc: int = config.FRIDAY_CUTOFF_UTC_HOUR,
) -> pd.DataFrame:
    """Create binary meta-labels & R-multiples with strictly conservative bar-close ATR trailing."""
    n = len(df)
    meta_label = np.full(n, np.nan, dtype=float)
    meta_r_mult = np.full(n, np.nan, dtype=float)
    if n <= horizon:
        return pd.DataFrame({"meta_label": meta_label, "meta_r_mult": meta_r_mult}, index=df.index)

    ts_idx = pd.DatetimeIndex(df["time"])
    ts_idx = ts_idx.tz_localize("UTC") if ts_idx.tz is None else ts_idx.tz_convert("UTC")
    dows = ts_idx.day_of_week.to_numpy()
    hours = ts_idx.hour.to_numpy()
    utc_days = (ts_idx.normalize() - pd.Timestamp("1970-01-01", tz="UTC")).days.to_numpy()

    sides = np.asarray(primary_side, dtype=int)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    spreads = df["spread"].to_numpy(dtype=float)
    atrs = df["atr_14"].to_numpy(dtype=float)

    use_trail = trail_activate_atr is not None and trail_dist_atr is not None and trail_activate_atr > 0.0 and trail_dist_atr > 0.0

    for i in range(n - horizon):
        side = sides[i]
        if side == 0:
            continue
        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0.0:
            continue
        entry_idx = i + 1
        if close_before_weekend and (dows[entry_idx] >= 5 or (dows[entry_idx] == 4 and hours[entry_idx] >= friday_cutoff_utc)):
            continue

        raw_entry = opens[entry_idx]
        spread_usd = max(float(spreads[entry_idx]) * point_value, min_spread_usd)
        half_cost = spread_usd / 2.0 + slippage_per_side
        sl_dist = sl_mult * atr
        tp_dist = tp_mult * atr
        is_long = side == 1

        eff_entry = raw_entry + half_cost if is_long else raw_entry - half_cost
        sl_level = raw_entry - sl_dist if is_long else raw_entry + sl_dist
        tp_level = raw_entry + tp_dist if is_long else raw_entry - tp_dist

        be_lock = raw_entry + 2.0 * half_cost if is_long else raw_entry - 2.0 * half_cost
        act_dist = float(trail_activate_atr) * atr if use_trail else 0.0
        trail_dist = float(trail_dist_atr) * atr if use_trail else 0.0
        trail_armed = False
        best_px = raw_entry

        last_idx = i + horizon
        exit_idx = last_idx
        raw_exit = closes[last_idx]

        for j in range(entry_idx, last_idx + 1):
            if is_long:
                hit_sl = lows[j] <= sl_level
                hit_tp = highs[j] >= tp_level
            else:
                hit_sl = highs[j] >= sl_level
                hit_tp = lows[j] <= tp_level

            if hit_sl:
                exit_idx = j
                raw_exit = sl_level
                break
            if hit_tp:
                exit_idx = j
                raw_exit = tp_level
                break
            if close_before_weekend and dows[j] == 4 and hours[j] >= friday_cutoff_utc:
                exit_idx = j
                raw_exit = closes[j]
                break

            if use_trail:
                if is_long:
                    if highs[j] > best_px:
                        best_px = highs[j]
                    if best_px >= raw_entry + act_dist:
                        trail_armed = True
                        sl_level = max(sl_level, max(be_lock, best_px - trail_dist))
                else:
                    if lows[j] < best_px:
                        best_px = lows[j]
                    if best_px <= raw_entry - act_dist:
                        trail_armed = True
                        sl_level = min(sl_level, min(be_lock, best_px + trail_dist))

        eff_exit = raw_exit - half_cost if is_long else raw_exit + half_cost
        pnl_per_oz = (eff_exit - eff_entry) if is_long else (eff_entry - eff_exit)
        if swap_per_oz_per_night > 0.0:
            nights = max(0, int(utc_days[exit_idx] - utc_days[entry_idx]))
            pnl_per_oz -= nights * swap_per_oz_per_night

        meta_label[i] = 1.0 if pnl_per_oz > 0.0 else 0.0
        meta_r_mult[i] = pnl_per_oz / sl_dist

    return pd.DataFrame({"meta_label": meta_label, "meta_r_mult": meta_r_mult}, index=df.index)


def run_trailing_backtest(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    horizon: int,
    tp_mult: float,
    sl_mult: float,
    trail_activate_atr: float | None = None,
    trail_dist_atr: float | None = None,
    prob_sizing: bool = True,
) -> BacktestResult:
    """Sequential event-driven backtester with conservative end-of-bar ATR trailing stop."""
    n = len(df)
    ts_idx = pd.DatetimeIndex(df["time"])
    ts_idx = ts_idx.tz_localize("UTC") if ts_idx.tz is None else ts_idx.tz_convert("UTC")
    dows = ts_idx.day_of_week.to_numpy()
    hours = ts_idx.hour.to_numpy()
    utc_days = (ts_idx.normalize() - pd.Timestamp("1970-01-01", tz="UTC")).days.to_numpy()

    times = df["time"].to_numpy()
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    spreads = df["spread"].to_numpy(dtype=float)
    atrs = df["atr_14"].to_numpy(dtype=float)

    use_trail = trail_activate_atr is not None and trail_dist_atr is not None and trail_activate_atr > 0.0 and trail_dist_atr > 0.0
    equity = float(config.INITIAL_EQUITY)
    trades: list[dict[str, Any]] = []
    eq_records: list[dict[str, Any]] = []

    i = 0
    while i < n - 1:
        p_buy, p_sell = float(probs[i, 1]), float(probs[i, 2])
        direction, confidence = (1, p_buy) if (p_buy >= threshold and p_buy > p_sell) else ((-1, p_sell) if (p_sell >= threshold and p_sell > p_buy) else (0, 0.0))
        if direction == 0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        entry_idx = i + 1
        if config.CLOSE_BEFORE_WEEKEND and (dows[entry_idx] >= 5 or (dows[entry_idx] == 4 and hours[entry_idx] >= config.FRIDAY_CUTOFF_UTC_HOUR)):
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0.0 or equity <= 0.0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        raw_entry = opens[entry_idx]
        spread_usd = max(float(spreads[entry_idx]) * config.POINT_VALUE, config.MIN_SPREAD_USD)
        half_cost = spread_usd / 2.0 + config.SLIPPAGE_USD_PER_SIDE
        sl_dist = sl_mult * atr
        tp_dist = tp_mult * atr
        is_long = direction == 1

        eff_entry = raw_entry + half_cost if is_long else raw_entry - half_cost
        sl_price = raw_entry - sl_dist if is_long else raw_entry + sl_dist
        tp_price = raw_entry + tp_dist if is_long else raw_entry - tp_dist

        if prob_sizing:
            frac = float(np.clip((confidence - threshold) / max(config.PROB_SIZING_SPAN, 1e-9), 0.0, 1.0))
            mult = config.PROB_SIZING_MIN_MULT + frac * (config.PROB_SIZING_MAX_MULT - config.PROB_SIZING_MIN_MULT)
            eff_risk = config.RISK_PER_TRADE * mult
        else:
            eff_risk = config.RISK_PER_TRADE

        units = min((equity * eff_risk) / sl_dist, (equity * config.MAX_LEVERAGE) / max(raw_entry, 1e-6))
        if units <= 0.0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        last_idx = min(i + horizon, n - 1)
        exit_idx = last_idx
        raw_exit = closes[last_idx]
        exit_reason = "TIMEOUT"

        be_lock = raw_entry + 2.0 * half_cost if is_long else raw_entry - 2.0 * half_cost
        act_dist = float(trail_activate_atr) * atr if use_trail else 0.0
        trail_dist = float(trail_dist_atr) * atr if use_trail else 0.0
        trail_armed = False
        best_px = raw_entry

        for j in range(entry_idx, last_idx + 1):
            hit_sl = (lows[j] <= sl_price) if is_long else (highs[j] >= sl_price)
            hit_tp = (highs[j] >= tp_price) if is_long else (lows[j] <= tp_price)
            if hit_sl:
                exit_idx, raw_exit = j, sl_price
                exit_reason = "TRAIL_SL" if trail_armed else "SL"
                break
            if hit_tp:
                exit_idx, raw_exit, exit_reason = j, tp_price, "TP"
                break
            if config.CLOSE_BEFORE_WEEKEND and dows[j] == 4 and hours[j] >= config.FRIDAY_CUTOFF_UTC_HOUR:
                exit_idx, raw_exit, exit_reason = j, closes[j], "WEEKEND_CLOSE"
                break

            if use_trail:
                if is_long:
                    if highs[j] > best_px:
                        best_px = highs[j]
                    if best_px >= raw_entry + act_dist:
                        trail_armed = True
                        sl_price = max(sl_price, max(be_lock, best_px - trail_dist))
                else:
                    if lows[j] < best_px:
                        best_px = lows[j]
                    if best_px <= raw_entry - act_dist:
                        trail_armed = True
                        sl_price = min(sl_price, min(be_lock, best_px + trail_dist))

        eff_exit = raw_exit - half_cost if is_long else raw_exit + half_cost
        pnl_per_oz = (eff_exit - eff_entry) if is_long else (eff_entry - eff_exit)
        nights = max(0, int(utc_days[exit_idx] - utc_days[entry_idx]))
        swap_per_oz = nights * config.SWAP_USD_PER_OZ_PER_NIGHT
        pnl_net_oz = pnl_per_oz - swap_per_oz
        pnl_usd = pnl_net_oz * units
        r_mult = pnl_net_oz / sl_dist
        equity = max(0.0, equity + pnl_usd)

        trades.append(
            {
                "signal_time": pd.Timestamp(times[i]),
                "entry_time": pd.Timestamp(times[entry_idx]),
                "exit_time": pd.Timestamp(times[exit_idx]),
                "side": "BUY" if is_long else "SELL",
                "confidence": confidence,
                "risk_pct_used": round(eff_risk * 100.0, 4),
                "entry_price": eff_entry,
                "exit_price": eff_exit,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "atr_14": atr,
                "initial_sl_usd_1oz": sl_dist,
                "units_oz": units,
                "spread_usd": spread_usd,
                "nights_held": nights,
                "swap_usd": round(swap_per_oz * units, 2),
                "exit_reason": exit_reason,
                "pnl_usd": pnl_usd,
                "r_multiple": r_mult,
                "equity_after": equity,
            }
        )
        eq_records.append({"time": times[exit_idx], "equity": equity})
        i = exit_idx

    trades_df = pd.DataFrame(trades)
    equity_curve = pd.DataFrame(eq_records)
    summary = _compute_summary(trades_df, equity_curve, config.INITIAL_EQUITY, equity, threshold)
    summary["max_r"] = round(float(trades_df["r_multiple"].max()), 2) if not trades_df.empty else 0.0
    return BacktestResult(summary=summary, trades_df=trades_df, equity_curve=equity_curve)


def verify_trailing_mechanics() -> None:
    """Verify conservative trailing check (SL tested before bar ratchet)."""
    times = pd.date_range("2026-01-05 08:00", periods=6, freq="1h", tz="UTC")
    # Signal bar 0 (ATR=10, entry open bar1=2000, SL=1985, TP=2080)
    # Bar 1: pushes high=2030 (+3.0 ATR >= +2.5 act), low=1990 (survives SL=1985) -> end-of-bar SL ratchets to 2030 - 15 = 2015
    # Bar 2: dips low=2014 (hits ratcheted SL=2015!) before high=2040 -> must exit at 2015 TRAIL_SL
    synth = pd.DataFrame(
        {
            "time": times,
            "open": [1998.0, 2000.0, 2028.0, 2030.0, 2030.0, 2030.0],
            "high": [2002.0, 2030.0, 2040.0, 2035.0, 2035.0, 2035.0],
            "low": [1995.0, 1990.0, 2014.0, 2025.0, 2025.0, 2025.0],
            "close": [2000.0, 2028.0, 2032.0, 2030.0, 2030.0, 2030.0],
            "spread": [20, 20, 20, 20, 20, 20],
            "atr_14": [10.0] * 6,
        }
    )
    probs = np.zeros((6, 3), dtype=float)
    probs[0, 1] = 0.60
    probs[1:, 0] = 1.0
    bt = run_trailing_backtest(
        synth, probs, threshold=0.50, horizon=5, tp_mult=8.0, sl_mult=1.5, trail_activate_atr=2.5, trail_dist_atr=1.5, prob_sizing=False
    )
    assert len(bt.trades_df) == 1
    assert bt.trades_df.iloc[0]["exit_reason"] == "TRAIL_SL"
    assert abs(float(bt.trades_df.iloc[0]["r_multiple"]) - 0.96) < 0.05
    print("Trailing stop mechanics check PASSED (conservative bar-order verified).")


def _fit_ensemble_fold(
    X_cand: pd.DataFrame,
    y_cand: np.ndarray,
    weights: np.ndarray,
    bar_indices: np.ndarray,
    test_first_bar_idx: int,
    embargo_bars: int,
    use_ensemble: bool,
) -> tuple[lgb.LGBMClassifier, Any | None, Pipeline | None]:
    eligible_pos = np.flatnonzero(bar_indices < (test_first_bar_idx - embargo_bars))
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
    inner_val_first = int(bar_indices[val_pos[0]])
    tr_pos = spaced_pos[bar_indices[spaced_pos] < (inner_val_first - embargo_bars)]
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

    hgb: HistGradientBoostingClassifier | None = None
    et_pipe: Pipeline | None = None
    if use_ensemble:
        hgb = HistGradientBoostingClassifier(
            max_depth=3,
            max_leaf_nodes=8,
            min_samples_leaf=60,
            l2_regularization=20.0,
            learning_rate=0.02,
            max_iter=400,
            early_stopping=True,
            random_state=42,
        )
        hgb.fit(X_tr, y_tr, sample_weight=w_tr)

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

    return clf, hgb, et_pipe


def _predict_fold(clf: lgb.LGBMClassifier, hgb: Any | None, et_pipe: Pipeline | None, X_rows: pd.DataFrame) -> np.ndarray:
    p_lgb = np.clip(clf.predict_proba(X_rows)[:, 1], 1e-6, 1.0 - 1e-6)
    if hgb is None or et_pipe is None:
        return p_lgb
    p_hgb = np.clip(hgb.predict_proba(X_rows)[:, 1], 1e-6, 1.0 - 1e-6)
    p_et = np.clip(et_pipe.predict_proba(X_rows)[:, 1], 1e-6, 1.0 - 1e-6)
    return 0.50 * p_lgb + 0.25 * p_hgb + 0.25 * p_et


def simulate_100_opsi1(
    trades_df: pd.DataFrame,
    start_year: int,
    risk_pct: float = 0.10,
    max_sl_early: float = 35.0,
    lev: float = 500.0,
) -> dict[str, Any]:
    """Simulate $100 Standard Opsi 1 (Non-Asia 07-23 UTC, Skip SL>$35 if eq<$200, Compound 10%)."""
    if trades_df.empty:
        return {"final_eq": 100.0, "min_eq": 100.0, "max_dd": 0.0, "tr": 0, "sk": 0, "mc": False}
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
        sl_1oz = float(r["initial_sl_usd_1oz"])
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


def eval_variant(
    spec: dict[str, Any],
    feat_df: pd.DataFrame,
    base_primary: pd.DataFrame,
    meta_mats: dict[str, tuple[pd.DataFrame, list[str]]],
) -> tuple[dict[str, Any], dict[float, BacktestResult]]:
    t0 = time.perf_counter()
    name = spec["name"]
    mat_X, cols = meta_mats[spec["feat_key"]]
    non_asia = bool(spec.get("non_asia", False))
    horizon = int(spec["horizon"])
    tp_mult = float(spec["tp_mult"])
    sl_mult = float(spec["sl_mult"])
    trail_act = spec.get("trail_act")
    trail_dist = spec.get("trail_dist")
    use_ens = bool(spec.get("ensemble", False))
    embargo_bars = horizon + 2

    primary_df = base_primary.copy()
    if non_asia:
        next_hr = (feat_df["time"] + pd.Timedelta(hours=1)).dt.hour
        primary_df.loc[next_hr < 7, "primary_side"] = 0

    meta_labels = create_trailing_meta_labels(
        feat_df,
        primary_df["primary_side"],
        horizon=horizon,
        tp_mult=tp_mult,
        sl_mult=sl_mult,
        trail_activate_atr=trail_act,
        trail_dist_atr=trail_dist,
    )
    cand_mask = (primary_df["primary_side"] != 0) & meta_labels["meta_label"].notna()
    cand_bars = np.flatnonzero(cand_mask.to_numpy())
    X_cand = mat_X.iloc[cand_bars][cols].reset_index(drop=True)
    y_cand = meta_labels["meta_label"].iloc[cand_bars].astype(int).to_numpy()
    r_cand = meta_labels["meta_r_mult"].iloc[cand_bars].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(feat_df)
    times = feat_df["time"]
    end_time = times.iloc[n_total - horizon - 1]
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
        clf, hgb, et = _fit_ensemble_fold(
            X_cand, y_cand, weights, cand_bars, t_first, embargo_bars, use_ensemble=use_ens
        )
        cand_pos = np.flatnonzero((cand_bars >= t_first) & (cand_bars <= t_last))
        if len(cand_pos) > 0:
            p_win = _predict_fold(clf, hgb, et, X_cand.iloc[cand_pos])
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

    meta_probs = np.zeros((len(oos_df), 3), dtype=float)
    meta_probs[oos_sides == 1, 1] = oos_p_win[oos_sides == 1]
    meta_probs[oos_sides == -1, 2] = oos_p_win[oos_sides == -1]
    meta_probs[oos_sides == 0, 0] = 1.0

    sweep: list[dict[str, Any]] = []
    bt_map: dict[float, BacktestResult] = {}
    for thr in THR_GRID:
        bt = run_trailing_backtest(
            oos_df, meta_probs, threshold=thr, horizon=horizon, tp_mult=tp_mult, sl_mult=sl_mult,
            trail_activate_atr=trail_act, trail_dist_atr=trail_dist, prob_sizing=True
        )
        sweep.append(bt.summary)
        bt_map[thr] = bt

    elig = [s for s in sweep if s["total_trades"] >= 100]
    best_s = max(elig if elig else sweep, key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]))

    bt_52 = bt_map[0.52]
    std100_opsi1 = {str(yr): simulate_100_opsi1(bt_52.trades_df, start_year=yr) for yr in (2024, 2025, 2026)}

    elapsed = round(time.perf_counter() - t0, 1)
    res = {
        "name": name,
        "feat_key": spec["feat_key"],
        "n_features": len(cols),
        "ensemble": use_ens,
        "non_asia": non_asia,
        "geometry": f"SL={sl_mult}/TP={tp_mult}/H={horizon}/Trail={trail_act}/{trail_dist}",
        "roc_auc_all": round(roc_all, 4),
        "roc_auc_spaced": round(roc_sp, 4),
        "brier": round(brier, 4),
        "at_050": bt_map[0.50].summary,
        "at_052": bt_52.summary,
        "best_100plus": best_s,
        "std100_opsi1_at_052": std100_opsi1,
        "sweep": sweep,
        "elapsed_sec": elapsed,
    }
    return res, bt_map


def main() -> int:
    verify_trailing_mechanics()
    print("Loading raw Parquet & bond macro datasets...")
    datasets = load_raw_data()
    bond_h1 = _ensure_bond_datasets()
    xau_h1 = datasets[f"{config.PRIMARY_SYMBOL}_H1"]
    xau_h4 = datasets[f"{config.PRIMARY_SYMBOL}_H4"]
    xau_d1 = datasets[f"{config.PRIMARY_SYMBOL}_D1"]
    intermarket_h1 = {sym: datasets[f"{sym}_H1"] for sym in config.INTERMARKET_SYMBOLS}

    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket_h1, drop_na=True)
    primary_df = generate_ema_adx_signals(feat_df)
    base_X, base_cols = build_ema_meta_features(feat_df, primary_df)

    valid_base = base_X[base_cols].notna().all(axis=1)
    feat_df = feat_df.loc[valid_base].reset_index(drop=True)
    primary_df = primary_df.loc[valid_base].reset_index(drop=True)
    base_X = base_X.loc[valid_base].reset_index(drop=True)

    verify_phase5_causality(feat_df, primary_df, base_X, xau_d1, bond_h1)

    pdhl_X, pd_cols = _attach_pdhl_features(feat_df, xau_d1, primary_df, base_X)
    full_X, bond_cols = _attach_bond_macro_features(feat_df, primary_df, pdhl_X, bond_h1)

    meta_mats = {
        "base39": (base_X, base_cols),
        "pdhl45": (pdhl_X, base_cols + pd_cols),
        "full57": (full_X, base_cols + pd_cols + bond_cols),
    }
    print(f"Prepared feature matrices: base={len(base_cols)}, pdhl={len(base_cols+pd_cols)}, full={len(base_cols+pd_cols+bond_cols)}")

    variants = [
        {"name": "0_phase4_baseline", "feat_key": "base39", "ensemble": False, "non_asia": False, "sl_mult": 1.5, "tp_mult": 3.6, "horizon": 48, "trail_act": None, "trail_dist": None},
        {"name": "1_p5_pdhl_only", "feat_key": "pdhl45", "ensemble": False, "non_asia": False, "sl_mult": 1.5, "tp_mult": 3.6, "horizon": 48, "trail_act": None, "trail_dist": None},
        {"name": "2_p5_pdhl_bonds", "feat_key": "full57", "ensemble": False, "non_asia": False, "sl_mult": 1.5, "tp_mult": 3.6, "horizon": 48, "trail_act": None, "trail_dist": None},
        {"name": "3_p5_pdhl_bonds_ens", "feat_key": "full57", "ensemble": True, "non_asia": False, "sl_mult": 1.5, "tp_mult": 3.6, "horizon": 48, "trail_act": None, "trail_dist": None},
        {"name": "4_p5_trail_20_15_base", "feat_key": "base39", "ensemble": False, "non_asia": False, "sl_mult": 1.5, "tp_mult": 8.0, "horizon": 72, "trail_act": 2.0, "trail_dist": 1.5},
        {"name": "5_p5_trail_25_15_base", "feat_key": "base39", "ensemble": False, "non_asia": False, "sl_mult": 1.5, "tp_mult": 8.0, "horizon": 72, "trail_act": 2.5, "trail_dist": 1.5},
        {"name": "6_p5_full_trail_25_15", "feat_key": "full57", "ensemble": True, "non_asia": False, "sl_mult": 1.5, "tp_mult": 8.0, "horizon": 72, "trail_act": 2.5, "trail_dist": 1.5},
        {"name": "7_p5_full_trail_nonasia", "feat_key": "full57", "ensemble": True, "non_asia": True, "sl_mult": 1.5, "tp_mult": 8.0, "horizon": 72, "trail_act": 2.5, "trail_dist": 1.5},
    ]

    results: list[dict[str, Any]] = []
    bt_maps: dict[str, dict[float, BacktestResult]] = {}

    for spec in variants:
        print(f"Running {spec['name']}...")
        r, btm = eval_variant(spec, feat_df, primary_df, meta_mats)
        results.append(r)
        bt_maps[spec["name"]] = btm
        s50, s52 = r["at_050"], r["at_052"]
        print(
            f"  Done {r['elapsed_sec']}s | AUC(sp)={r['roc_auc_spaced']:.4f} | "
            f"thr=0.50: {s50['total_trades']}tr PF={s50['profit_factor']:.3f} Ret={s50['total_return_pct']:+.2f}% DD={s50['max_drawdown_pct']:.2f}% Sh={s50['sharpe_daily']:+.3f} MaxR={s50['max_r']:.2f} | "
            f"thr=0.52: {s52['total_trades']}tr PF={s52['profit_factor']:.3f} Ret={s52['total_return_pct']:+.2f}% Sh={s52['sharpe_daily']:+.3f}"
        )

    for lbl, key in [("AT THRESHOLD 0.50", "at_050"), ("AT THRESHOLD 0.52", "at_052")]:
        print(f"\n=== PHASE 5 ABLATION {lbl} (OOS 2021-2026, Full Friction) ===")
        hdr = f"{'Variant':<24} | {'Tr':>4} | {'WR':>6} | {'PF':>5} | {'Ret%':>8} | {'DD%':>6} | {'Sharpe':>6} | {'MaxR':>5} | {'AUC':>6}"
        print(hdr)
        print("-" * len(hdr))
        for r in results:
            s = r[key]
            print(
                f"{r['name']:<24} | {s['total_trades']:>4} | {s['win_rate']*100:>5.1f}% | {s['profit_factor']:>5.3f} | "
                f"{s['total_return_pct']:>+7.2f}% | {s['max_drawdown_pct']:>5.2f}% | {s['sharpe_daily']:>+6.3f} | "
                f"{s.get('max_r', 0):>5.2f} | {r['roc_auc_spaced']:>6.4f}"
            )

    print("\n=== $100 STANDARD ACCOUNT OPSI 1 (thr=0.52, Non-Asia 07-23 UTC, Skip SL>$35 if eq<$200, Compound 10%) ===")
    for r in results:
        o = r["std100_opsi1_at_052"]
        print(
            f"{r['name']:<24} | "
            f"2024->${o['2024']['final_eq']:7.2f} (min${o['2024']['min_eq']:5.1f}, DD{o['2024']['max_dd']:4.1f}%) | "
            f"2025->${o['2025']['final_eq']:7.2f} (DD{o['2025']['max_dd']:4.1f}%) | "
            f"2026->${o['2026']['final_eq']:7.2f} (min${o['2026']['min_eq']:5.1f}, DD{o['2026']['max_dd']:4.1f}%)"
        )

    best_var = max(results, key=lambda r: (r["at_052"]["sharpe_daily"], r["at_052"]["profit_factor"], r["at_052"]["total_return_pct"]))
    print(f"\n=== TOP VARIANT AT thr=0.52: {best_var['name']} ===")
    for y in best_var["at_052"]["yearly_summary"]:
        print(f"  {y['year']}: trades={y['trades']:>4}, WR={y['win_rate']*100:>5.1f}%, PF={y['profit_factor']:>5.2f}, net=${y['net_pnl_usd']:>8.2f}")

    best_bt = bt_maps[best_var["name"]][0.52]
    if not best_bt.trades_df.empty:
        best_bt.trades_df.to_csv(PHASE5_BEST_TRADES_PATH, index=False)
        print(f"Saved best Phase 5 OOS trades: {PHASE5_BEST_TRADES_PATH}")

    PHASE5_REPORT_PATH.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "variants": results,
                "top_variant_at_052": best_var["name"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Phase 5 report: {PHASE5_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
