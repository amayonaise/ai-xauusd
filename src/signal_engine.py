"""Phase 3.5 live/latest closed H1 candle inference engine (EMA+ADX + Pure LGBM + Weekend/News)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
from src.data_loader import fetch_latest_bundle
from src.features import build_features
from src.news_filter import check_news_blackout
from src.primary_strategy import (
    build_ema_meta_features,
    build_trend_pullback_meta_features,
    generate_ema_adx_signals,
    generate_trend_pullback_signals,
)

STRATEGY_SPECS: dict[str, dict[str, Any]] = {
    "phase4_sniper": {
        "label": "Phase 4.2 · Bag10+Temp Sniper (0.52 · Non-Asia · SELL D1↓)",
        "primary_label": "EMA+ADX",
        "model_path": config.PHASE42_MODEL_PATH,
        "primary_fn": generate_ema_adx_signals,
        "meta_fn": build_ema_meta_features,
        "default_threshold": config.PHASE4_SNIPER_THRESHOLD,
        "non_asia_start_utc": config.PHASE4_SNIPER_NON_ASIA_START_UTC,
        "sell_d1_down_only": config.PHASE4_SNIPER_SELL_D1_DOWN_ONLY,
    },
    "phase4": {
        "label": "Phase 4 R-Weighted Trend (EMA+ADX MTF)",
        "primary_label": "EMA+ADX",
        "model_path": config.PHASE4_MODEL_PATH,
        "primary_fn": generate_ema_adx_signals,
        "meta_fn": build_ema_meta_features,
    },
    "phase35": {
        "label": "Phase 3.5 Trend (EMA+ADX MTF)",
        "primary_label": "EMA+ADX",
        "model_path": config.PHASE35_MODEL_PATH,
        "primary_fn": generate_ema_adx_signals,
        "meta_fn": build_ema_meta_features,
    },
    "pullback": {
        "label": "Trend-Pullback H1 (D1+H4 + Dip)",
        "primary_label": "D1+H4 Pullback",
        "model_path": config.PB_MODEL_PATH,
        "primary_fn": generate_trend_pullback_signals,
        "meta_fn": build_trend_pullback_meta_features,
    },
}


def _extract_binary_shap(
    clf: Any,
    X_row: pd.DataFrame,
    feature_cols: list[str],
    top_k: int = 5,
    meta_model: Any = None,
) -> list[dict[str, Any]]:
    """Extract top-k local TreeSHAP contributions from the LightGBM model or ensemble."""
    if meta_model is not None and hasattr(meta_model, "mean_shap_contrib"):
        raw_contrib = meta_model.mean_shap_contrib(X_row)
    else:
        raw_contrib = clf.booster_.predict(X_row, pred_contrib=True)
    arr = np.asarray(raw_contrib, dtype=float)
    n_features = len(feature_cols)

    if arr.ndim == 2 and arr.shape[1] >= n_features:
        shap_vals = arr[0, :n_features]
    elif arr.ndim == 1 and arr.shape[0] >= n_features:
        shap_vals = arr[:n_features]
    else:
        return []

    row_vals = X_row.iloc[0].to_numpy(dtype=float)
    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]

    drivers: list[dict[str, Any]] = []
    for idx in order:
        drivers.append(
            {
                "feature": feature_cols[idx],
                "value": round(float(row_vals[idx]), 5),
                "shap_contrib": round(float(shap_vals[idx]), 5),
            }
        )
    return drivers


def _predict_meta_probs(
    meta_model: Any,
    X_row: pd.DataFrame,
) -> tuple[float, float | None, float | None]:
    if hasattr(meta_model, "predict_components"):
        p_cal, p_lgbm, p_lin = meta_model.predict_components(X_row)
        return float(p_cal[0]), float(p_lgbm[0]), float(p_lin[0])
    p_win = float(meta_model.predict_proba_win(X_row)[0])
    return p_win, p_win, None


def generate_latest_signal(
    balance: float = config.INITIAL_EQUITY,
    risk_pct: float = config.RISK_PER_TRADE * 100.0,
    model_path: Path | None = None,
    threshold_override: float | None = None,
    ignore_news: bool = False,
    offline_news: bool = False,
    use_prob_sizing: bool = True,
    market_bundle: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]] | None = None,
    strategy: str = config.DEFAULT_LIVE_STRATEGY,
) -> dict[str, Any]:
    """Evaluate latest closed H1 candle for the selected strategy + Weekend & News Guards."""
    if strategy not in STRATEGY_SPECS:
        raise ValueError(f"Unsupported strategy '{strategy}'. Expected one of {list(STRATEGY_SPECS)}.")
    spec = STRATEGY_SPECS[strategy]
    resolved_model_path = model_path if model_path is not None else spec["model_path"]

    if not resolved_model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {resolved_model_path}. Run training script first."
        )

    bundle = joblib.load(resolved_model_path)
    meta_model = bundle["model"]
    phase_num = bundle.get("phase", 3.5)
    feature_cols: list[str] = bundle["meta_feature_columns"]
    threshold: float = float(
        threshold_override
        if threshold_override is not None
        else spec.get("default_threshold", bundle["selected_threshold"])
    )
    tb = bundle["triple_barrier"]
    tp_mult = float(tb["tp_atr_mult"])
    sl_mult = float(tb["sl_atr_mult"])
    horizon = int(tb["horizon_bars"])

    if market_bundle is None:
        xau_h1, xau_h4, xau_d1, intermarket = fetch_latest_bundle(
            h1_bars=600,
            h4_bars=300,
            d1_bars=150,
            drop_unclosed=True,
        )
    else:
        xau_h1, xau_h4, xau_d1, intermarket = market_bundle

    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket, drop_na=True)
    if feat_df.empty:
        raise RuntimeError("Feature dataframe is empty after warmup dropna.")

    primary_df = spec["primary_fn"](feat_df)
    meta_fn = spec["meta_fn"]
    primary_label = spec["primary_label"]
    meta_X_actual, _ = meta_fn(feat_df, primary_df, side_override=None)
    meta_X_buy, _ = meta_fn(feat_df, primary_df, side_override=1)
    meta_X_sell, _ = meta_fn(feat_df, primary_df, side_override=-1)

    latest = feat_df.iloc[-1]
    latest_prim = primary_df.iloc[-1]
    primary_side = int(latest_prim["primary_side"])

    close_price = float(latest["close"])
    atr_14 = float(latest["atr_14"])
    sl_dist = sl_mult * atr_14
    tp_dist = tp_mult * atr_14

    next_entry_dt = pd.Timestamp(latest["time"]) + pd.Timedelta(hours=1)
    weekend_blocked = bool(
        config.CLOSE_BEFORE_WEEKEND
        and (
            next_entry_dt.day_of_week >= 5
            or (
                next_entry_dt.day_of_week == 4
                and next_entry_dt.hour >= config.FRIDAY_CUTOFF_UTC_HOUR
            )
        )
    )

    news_info = check_news_blackout(
        now_utc=datetime.now(timezone.utc),
        allow_network=not offline_news,
    )
    news_blocked = bool(news_info["is_blocked"]) and not ignore_news
    non_asia_start = spec.get("non_asia_start_utc")
    asia_blocked = bool(non_asia_start is not None and next_entry_dt.hour < int(non_asia_start))
    d1_ema_diff_atr = float(latest["d1_ema_diff_atr"])
    sell_d1_down_only = bool(spec.get("sell_d1_down_only", False))
    d1_sell_blocked = bool(sell_d1_down_only and primary_side == -1 and d1_ema_diff_atr >= 0.0)

    X_buy_row = meta_X_buy[feature_cols].iloc[[-1]]
    X_sell_row = meta_X_sell[feature_cols].iloc[[-1]]
    wif_buy_p, wif_buy_lgbm, wif_buy_lin = _predict_meta_probs(meta_model, X_buy_row)
    wif_sell_p, wif_sell_lgbm, wif_sell_lin = _predict_meta_probs(meta_model, X_sell_row)

    p_lgbm: float | None = None
    p_linear: float | None = None

    if primary_side in (1, -1):
        primary_status = "BUY" if primary_side == 1 else "SELL"
        X_explain = meta_X_actual[feature_cols].iloc[[-1]]
        meta_win_prob, p_lgbm, p_linear = _predict_meta_probs(meta_model, X_explain)

        if weekend_blocked:
            signal = "HOLD"
            status_reason = f"Pre-Weekend Guard (Friday >= {config.FRIDAY_CUTOFF_UTC_HOUR:02d}:00 UTC)"
        elif news_blocked:
            signal = "HOLD"
            status_reason = "High-Impact USD News Blackout"
        elif asia_blocked:
            signal = "HOLD"
            status_reason = "Filtered by Non-Asia Guard (00:00–06:59 UTC)"
        elif d1_sell_blocked:
            signal = "HOLD"
            status_reason = "Filtered by D1-Trend SELL Guard (D1 Bullish/Flat)"
        elif meta_win_prob >= threshold:
            signal = primary_status
            if hasattr(meta_model, "models") and hasattr(meta_model, "temperature"):
                status_reason = f"{primary_label} Primary + Bag{len(meta_model.models)}-Temp LGBM Approved"
            else:
                status_reason = f"{primary_label} Primary + Pure LGBM Approved"
        else:
            signal = "HOLD"
            status_reason = "Filtered by Meta-AI"
        explain_side = primary_status
    else:
        primary_status = "NONE"
        meta_win_prob = None
        signal = "HOLD"
        if weekend_blocked:
            status_reason = f"Pre-Weekend Guard (Friday >= {config.FRIDAY_CUTOFF_UTC_HOUR:02d}:00 UTC)"
        elif news_blocked:
            status_reason = "High-Impact USD News Blackout"
        elif asia_blocked:
            status_reason = "Filtered by Non-Asia Guard (00:00–06:59 UTC)"
        else:
            status_reason = f"No {primary_label} Primary Signal"
        if wif_buy_p >= wif_sell_p:
            X_explain = X_buy_row
            explain_side = "WHAT-IF BUY"
        else:
            X_explain = X_sell_row
            explain_side = "WHAT-IF SELL"

    if signal in ("BUY", "SELL") and use_prob_sizing and meta_win_prob is not None:
        frac = float(np.clip((meta_win_prob - threshold) / max(config.PROB_SIZING_SPAN, 1e-9), 0.0, 1.0))
        size_mult = config.PROB_SIZING_MIN_MULT + frac * (
            config.PROB_SIZING_MAX_MULT - config.PROB_SIZING_MIN_MULT
        )
        effective_risk_pct = float(risk_pct) * size_mult
    else:
        size_mult = 1.0
        effective_risk_pct = float(risk_pct)

    if signal == "BUY":
        sl_price = round(close_price - sl_dist, 2)
        tp_price = round(close_price + tp_dist, 2)
    elif signal == "SELL":
        sl_price = round(close_price + sl_dist, 2)
        tp_price = round(close_price - tp_dist, 2)
    else:
        sl_price = None
        tp_price = None

    risk_usd = float(balance) * (effective_risk_pct / 100.0)
    raw_lots = risk_usd / max(sl_dist * config.CONTRACT_SIZE_OZ, 1e-9)
    suggested_lots = round(max(0.01, np.floor(raw_lots * 100.0) / 100.0), 2)

    drivers = _extract_binary_shap(
        clf=meta_model.clf,
        X_row=X_explain,
        feature_cols=feature_cols,
        top_k=5,
        meta_model=meta_model,
    )

    trend_age_bars = (
        int(round(float(latest_prim["trend_age_h1"]) * 50.0))
        if "trend_age_h1" in latest_prim.index
        else None
    )
    pullback_depth = (
        round(float(latest_prim["pullback_depth_atr"]), 2)
        if "pullback_depth_atr" in latest_prim.index
        else None
    )

    return {
        "phase": phase_num,
        "strategy": strategy,
        "strategy_label": spec["label"],
        "primary_label": primary_label,
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "candle_open_utc": latest["time"].strftime("%Y-%m-%d %H:%M UTC"),
        "candle_close_utc": next_entry_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "reference_price": round(close_price, 2),
        "atr_14": round(atr_14, 2),
        "spread_points": int(latest["spread"]),
        "primary_signal": primary_status,
        "signal": signal,
        "status_reason": status_reason,
        "threshold": round(threshold, 3),
        "meta_win_prob": round(meta_win_prob, 4) if meta_win_prob is not None else None,
        "ensemble_components": (
            {
                "lgbm": round(p_lgbm, 4) if p_lgbm is not None else None,
                "linear": round(p_linear, 4) if p_linear is not None else None,
            }
            if p_lgbm is not None
            else None
        ),
        "what_if_probs": {
            "BUY": round(wif_buy_p, 4),
            "BUY_lgbm": round(wif_buy_lgbm, 4) if wif_buy_lgbm is not None else None,
            "BUY_linear": round(wif_buy_lin, 4) if wif_buy_lin is not None else None,
            "SELL": round(wif_sell_p, 4),
            "SELL_lgbm": round(wif_sell_lgbm, 4) if wif_sell_lgbm is not None else None,
            "SELL_linear": round(wif_sell_lin, 4) if wif_sell_lin is not None else None,
        },
        "weekend_guard": {
            "enabled": config.CLOSE_BEFORE_WEEKEND,
            "is_blocked": weekend_blocked,
            "cutoff_utc": f"Fri {config.FRIDAY_CUTOFF_UTC_HOUR:02d}:00 UTC",
        },
        "session_guard": {
            "non_asia_only": non_asia_start is not None,
            "is_blocked": asia_blocked,
            "allowed_utc": (
                f"{int(non_asia_start):02d}:00–23:59 UTC"
                if non_asia_start is not None
                else "00:00–23:59 UTC"
            ),
        },
        "d1_sell_guard": {
            "enabled": sell_d1_down_only,
            "is_blocked": d1_sell_blocked,
            "d1_ema_diff_atr": round(d1_ema_diff_atr, 3),
        },
        "model_meta": {
            "ensemble_size": len(getattr(meta_model, "models", [meta_model.clf])),
            "temperature": round(float(getattr(meta_model, "temperature", 1.0)), 3),
        },
        "news_filter": {
            "ignore_news": ignore_news,
            "is_blocked": bool(news_info["is_blocked"]),
            "source": news_info["source"],
            "window_min": news_info["window_min"],
            "blocking_events": news_info["blocking_events"],
            "upcoming_events": news_info["upcoming_events"][:5],
        },
        "regime": {
            "efficiency_ratio_24": round(float(latest_prim["efficiency_ratio_24"]), 3),
            "efficiency_ratio_72": round(float(latest_prim["efficiency_ratio_72"]), 3),
            "atr_zscore_100": round(float(latest_prim["atr_zscore_100"]), 2),
            "trend_age_bars": trend_age_bars,
            "pullback_depth_atr": pullback_depth,
        },
        "setup": {
            "entry_ref": round(close_price, 2),
            "stop_loss": sl_price,
            "take_profit": tp_price,
            "sl_distance_usd": round(sl_dist, 2),
            "tp_distance_usd": round(tp_dist, 2),
            "sl_atr_mult": round(sl_mult, 2),
            "tp_atr_mult": round(tp_mult, 2),
            "rr_ratio": round(tp_mult / sl_mult, 2),
            "max_horizon_hours": horizon,
            "prob_sizing_enabled": use_prob_sizing,
            "size_mult": round(size_mult, 3),
            "effective_risk_pct": round(effective_risk_pct, 3),
            "risk_usd": round(risk_usd, 2),
            "suggested_lots": suggested_lots if signal != "HOLD" else 0.0,
        },
        "context": {
            "h1_rsi_14": round(float(latest["rsi_14"]), 2),
            "h1_adx_14": round(float(latest["adx_14"]), 2),
            "h1_ema_diff_atr": round(float(latest["ema20_vs_ema50_atr"]), 3),
            "h4_ema_diff_atr": round(float(latest["h4_ema_diff_atr"]), 3),
            "d1_ema_diff_atr": round(float(latest["d1_ema_diff_atr"]), 3),
            "usd_proxy_ret_24": round(float(latest["usd_proxy_ret_24"]), 5),
        },
        "explained_for": explain_side,
        "top_drivers": drivers,
    }
