"""API tests for the XAUUSD AI Quant Dashboard FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from dashboard import app as dashboard_app


def _disable_auth(monkeypatch) -> None:
    monkeypatch.setattr(config, "DASHBOARD_USER", "")
    monkeypatch.setattr(config, "DASHBOARD_PASSWORD", "")


def test_dashboard_index_html(monkeypatch) -> None:
    _disable_auth(monkeypatch)
    client = TestClient(dashboard_app.app)
    res = client.get("/")
    assert res.status_code == 200
    assert "XAUUSD AI Terminal" in res.text


def test_dashboard_backtest_endpoint(monkeypatch) -> None:
    _disable_auth(monkeypatch)
    client = TestClient(dashboard_app.app)
    res = client.get("/api/backtest")
    assert res.status_code == 200
    data = res.json()
    assert data["strategy"] == "phase4"
    assert "selected_pure_lgbm_scaled_same_thr" in data
    assert data["selected_pure_lgbm_scaled_same_thr"]["threshold"] == 0.50
    assert len(data["equity_curve"]) > 50
    assert len(data["top_features"]) == 15
    assert "all_trades" in data
    assert len(data["all_trades"]) == data["selected_pure_lgbm_scaled_same_thr"]["total_trades"]
    sample = data["all_trades"][0]
    for k in ("trade_no", "entry_date", "exit_date", "side", "exit_reason", "pnl_usd", "r_multiple", "equity_after"):
        assert k in sample
    times = [pt["time"] for pt in data["equity_curve"]]
    assert times == sorted(set(times))
    keys = {row["key"] for row in data.get("all_models_comparison", [])}
    assert {"phase4", "phase35", "pullback", "session_breakout", "mean_reversion"}.issubset(keys)


def test_dashboard_paper_status_endpoint(monkeypatch) -> None:
    _disable_auth(monkeypatch)
    client = TestClient(dashboard_app.app)
    res = client.get("/api/paper/status")
    assert res.status_code == 200
    data = res.json()
    assert "current_equity" in data
    assert "closed_summary" in data


def test_dashboard_overview_endpoint_mocked(monkeypatch) -> None:
    _disable_auth(monkeypatch)
    times = pd.date_range("2026-11-20 00:00", periods=100, freq="1h", tz="UTC")
    h1 = pd.DataFrame(
        {
            "time": times,
            "open": np.linspace(3600.0, 3650.0, 100),
            "high": np.linspace(3605.0, 3655.0, 100),
            "low": np.linspace(3595.0, 3645.0, 100),
            "close": np.linspace(3602.0, 3652.0, 100),
            "tick_volume": np.full(100, 1000, dtype=int),
            "spread": np.full(100, 15, dtype=int),
            "real_volume": np.zeros(100, dtype=int),
        }
    )

    monkeypatch.setattr(
        dashboard_app,
        "fetch_latest_bundle",
        lambda **kwargs: (h1, h1.iloc[:20], h1.iloc[:10], {}),
    )
    monkeypatch.setattr(
        dashboard_app,
        "generate_latest_signal",
        lambda **kwargs: {
            "phase": 3.5,
            "symbol": "XAUUSD",
            "timeframe": "H1",
            "candle_open_utc": "2026-11-27 21:00 UTC",
            "candle_close_utc": "2026-11-27 22:00 UTC",
            "reference_price": 3652.0,
            "atr_14": 18.5,
            "spread_points": 15,
            "primary_signal": "NONE",
            "signal": "HOLD",
            "status_reason": "No EMA+ADX Primary Signal",
            "threshold": 0.34,
            "meta_win_prob": None,
            "what_if_probs": {"BUY": 0.32, "SELL": 0.33},
            "weekend_guard": {"enabled": True, "is_blocked": False, "cutoff_utc": "Fri 20:00 UTC"},
            "news_filter": {
                "ignore_news": False,
                "is_blocked": False,
                "source": "fresh_cache",
                "window_min": "-60m / +60m",
                "blocking_events": [],
                "upcoming_events": [],
            },
            "regime": {
                "efficiency_ratio_24": 0.34,
                "efficiency_ratio_72": 0.12,
                "atr_zscore_100": -0.5,
                "trend_age_bars": 12,
            },
            "setup": {
                "entry_ref": 3652.0,
                "stop_loss": None,
                "take_profit": None,
                "sl_distance_usd": 27.75,
                "tp_distance_usd": 66.6,
                "rr_ratio": 2.4,
                "max_horizon_hours": 48,
                "prob_sizing_enabled": True,
                "size_mult": 1.0,
                "effective_risk_pct": 1.0,
                "risk_usd": 100.0,
                "suggested_lots": 0.0,
            },
            "context": {
                "h1_rsi_14": 58.0,
                "h1_adx_14": 25.0,
                "h1_ema_diff_atr": 1.1,
                "h4_ema_diff_atr": -0.8,
                "d1_ema_diff_atr": -1.2,
                "usd_proxy_ret_24": 0.002,
            },
            "explained_for": "WHAT-IF SELL",
            "top_drivers": [{"feature": "aligned_d1_trend", "value": 1.2, "shap_contrib": 0.04}],
        },
    )

    client = TestClient(dashboard_app.app)
    res = client.get("/api/overview")
    assert res.status_code == 200
    data = res.json()
    assert data["mt5_connected"] is True
    assert data["signal"]["signal"] == "HOLD"
    assert len(data["candles"]) == 100


def test_dashboard_backtest_pullback_and_comparison(monkeypatch) -> None:
    _disable_auth(monkeypatch)
    client = TestClient(dashboard_app.app)
    res = client.get("/api/backtest?strategy=pullback")
    assert res.status_code == 200
    data = res.json()
    assert data["strategy"] == "pullback"
    assert len(data["equity_curve"]) > 50
    comp = data.get("all_models_comparison", [])
    keys = {row["key"] for row in comp}
    assert {"phase35", "pullback", "session_breakout", "mean_reversion"}.issubset(keys)

    bad = client.get("/api/backtest?strategy=unknown")
    assert bad.status_code == 400


def test_dashboard_overview_pullback_strategy_param(monkeypatch) -> None:
    _disable_auth(monkeypatch)
    times = pd.date_range("2026-11-20 00:00", periods=60, freq="1h", tz="UTC")
    h1 = pd.DataFrame(
        {
            "time": times,
            "open": np.linspace(3600.0, 3630.0, 60),
            "high": np.linspace(3602.0, 3632.0, 60),
            "low": np.linspace(3598.0, 3628.0, 60),
            "close": np.linspace(3601.0, 3631.0, 60),
            "tick_volume": np.full(60, 1000, dtype=int),
            "spread": np.full(60, 15, dtype=int),
            "real_volume": np.zeros(60, dtype=int),
        }
    )
    seen_strategies: list[str] = []
    monkeypatch.setattr(
        dashboard_app,
        "fetch_latest_bundle",
        lambda **kwargs: (h1, h1.iloc[:20], h1.iloc[:10], {}),
    )

    def _fake_signal(**kwargs):
        seen_strategies.append(kwargs.get("strategy", "phase35"))
        return {
            "phase": "pb_h1",
            "strategy": "pullback",
            "strategy_label": "Trend-Pullback H1 (D1+H4 + Dip)",
            "primary_label": "D1+H4 Pullback",
            "symbol": "XAUUSD",
            "timeframe": "H1",
            "candle_open_utc": "2026-11-27 21:00 UTC",
            "candle_close_utc": "2026-11-27 22:00 UTC",
            "reference_price": 3631.0,
            "atr_14": 15.0,
            "spread_points": 15,
            "primary_signal": "NONE",
            "signal": "HOLD",
            "status_reason": "No D1+H4 Pullback Primary Signal",
            "threshold": 0.34,
            "meta_win_prob": None,
            "what_if_probs": {"BUY": 0.31, "SELL": 0.25},
            "weekend_guard": {"enabled": True, "is_blocked": False, "cutoff_utc": "Fri 20:00 UTC"},
            "news_filter": {"ignore_news": False, "is_blocked": False, "source": "cache", "window_min": "-60/+60", "blocking_events": [], "upcoming_events": []},
            "regime": {"efficiency_ratio_24": 0.2, "efficiency_ratio_72": 0.1, "atr_zscore_100": 0.0, "trend_age_bars": None, "pullback_depth_atr": 0.0},
            "setup": {"entry_ref": 3631.0, "stop_loss": None, "take_profit": None, "sl_distance_usd": 22.5, "tp_distance_usd": 48.0, "sl_atr_mult": 1.5, "tp_atr_mult": 3.2, "rr_ratio": 2.13, "max_horizon_hours": 48, "prob_sizing_enabled": True, "size_mult": 1.0, "effective_risk_pct": 1.0, "risk_usd": 100.0, "suggested_lots": 0.0},
            "context": {"h1_rsi_14": 50.0, "h1_adx_14": 18.0, "h1_ema_diff_atr": 0.4, "h4_ema_diff_atr": 0.7, "d1_ema_diff_atr": 1.1, "usd_proxy_ret_24": 0.0},
            "explained_for": "WHAT-IF BUY",
            "top_drivers": [],
        }

    monkeypatch.setattr(dashboard_app, "generate_latest_signal", _fake_signal)
    client = TestClient(dashboard_app.app)
    res = client.get("/api/overview?strategy=pullback")
    assert res.status_code == 200
    assert res.json()["strategy"] == "pullback"
    assert seen_strategies == ["pullback"]

    bad = client.get("/api/overview?strategy=unknown")
    assert bad.status_code == 400


def test_dashboard_backtest_phase4_sniper_and_defaults(monkeypatch, tmp_path: Path) -> None:
    _disable_auth(monkeypatch)
    client = TestClient(dashboard_app.app)
    res = client.get("/api/backtest?strategy=phase4_sniper")
    assert res.status_code == 200
    data = res.json()
    assert data["strategy"] == "phase4_sniper"
    assert data["selected_pure_lgbm_scaled_same_thr"]["threshold"] == 0.52
    assert len(data["all_trades"]) == data["selected_pure_lgbm_scaled_same_thr"]["total_trades"]
    assert len(data["all_trades"]) > 20
    for tr in data["all_trades"]:
        assert tr["confidence"] >= 0.52
        entry_hr = int(tr["entry_time"].split(" ")[1].split(":")[0])
        assert entry_hr >= 7

    comp_keys = {row["key"] for row in data.get("all_models_comparison", [])}
    assert "phase4_sniper" in comp_keys

    from src.paper_trader import PaperTrader
    pt = PaperTrader(db_path=tmp_path / "pt_default.db", notify=False)
    assert pt.strategy == "phase4_sniper"


def test_signal_engine_phase4_sniper_non_asia_guard(monkeypatch) -> None:
    from src import signal_engine

    # Build 260 H1 bars ending at 02:00 UTC (next entry 03:00 UTC -> Asian session)
    h1_times = pd.date_range("2026-11-21 07:00", periods=260, freq="1h", tz="UTC")
    h4_times = pd.date_range("2026-10-01 00:00", periods=400, freq="4h", tz="UTC")
    d1_times = pd.date_range("2026-06-01 00:00", periods=200, freq="1D", tz="UTC")

    def _mk(times_idx, base=3600.0):
        n = len(times_idx)
        closes = base - np.linspace(0.0, 40.0, n)
        return pd.DataFrame(
            {
                "time": times_idx,
                "open": closes + 1.0,
                "high": closes + 5.0,
                "low": closes - 5.0,
                "close": closes,
                "tick_volume": np.full(n, 1000, dtype=int),
                "spread": np.full(n, 15, dtype=int),
                "real_volume": np.zeros(n, dtype=int),
            }
        )

    h1 = _mk(h1_times)
    bundle = (
        h1,
        _mk(h4_times),
        _mk(d1_times),
        {sym: _mk(h1_times, base=100.0) for sym in config.INTERMARKET_SYMBOLS},
    )
    assert bundle[0]["time"].iloc[-1].hour == 2  # next_entry_dt.hour == 3 (Asian session)

    monkeypatch.setattr(signal_engine, "check_news_blackout", lambda **kw: {"is_blocked": False, "source": "stub", "window_min": "-60/+60", "blocking_events": [], "upcoming_events": []})
    sig = signal_engine.generate_latest_signal(
        market_bundle=bundle,
        strategy="phase4_sniper",
        offline_news=True,
    )
    assert sig["strategy"] == "phase4_sniper"
    assert sig["threshold"] == 0.52
    assert sig["signal"] == "HOLD"
    assert "Non-Asia" in sig["status_reason"]
    assert sig["session_guard"]["non_asia_only"] is True
    assert sig["session_guard"]["is_blocked"] is True


def test_signal_engine_phase4_sniper_d1_sell_guard(monkeypatch) -> None:
    from src import signal_engine

    # Build 260 H1 bars ending at 11:00 UTC (next entry 12:00 UTC -> active Non-Asia session)
    h1_times = pd.date_range("2026-11-21 16:00", periods=260, freq="1h", tz="UTC")
    h4_times = pd.date_range("2026-10-01 00:00", periods=400, freq="4h", tz="UTC")
    d1_times = pd.date_range("2026-06-01 00:00", periods=200, freq="1D", tz="UTC")

    def _mk(times_idx, base=3600.0):
        n = len(times_idx)
        closes = base - np.linspace(0.0, 40.0, n)
        return pd.DataFrame(
            {
                "time": times_idx,
                "open": closes + 1.0,
                "high": closes + 5.0,
                "low": closes - 5.0,
                "close": closes,
                "tick_volume": np.full(n, 1000, dtype=int),
                "spread": np.full(n, 15, dtype=int),
                "real_volume": np.zeros(n, dtype=int),
            }
        )

    h1 = _mk(h1_times)
    bundle = (
        h1,
        _mk(h4_times),
        _mk(d1_times),
        {sym: _mk(h1_times, base=100.0) for sym in config.INTERMARKET_SYMBOLS},
    )
    assert bundle[0]["time"].iloc[-1].hour == 11

    monkeypatch.setattr(signal_engine, "check_news_blackout", lambda **kw: {"is_blocked": False, "source": "stub", "window_min": "-60/+60", "blocking_events": [], "upcoming_events": []})
    monkeypatch.setattr(signal_engine, "_predict_meta_probs", lambda meta_model, X_row: (0.62, 0.62, None))

    orig_build_features = signal_engine.build_features

    def _feat_d1_up(*args, **kwargs):
        df = orig_build_features(*args, **kwargs)
        df = df.copy()
        df["d1_ema_diff_atr"] = 0.85
        return df

    monkeypatch.setattr(signal_engine, "build_features", _feat_d1_up)
    monkeypatch.setattr(
        signal_engine,
        "generate_ema_adx_signals",
        lambda df: pd.DataFrame(
            {
                "primary_side": np.full(len(df), -1, dtype=int),
                "efficiency_ratio_24": np.full(len(df), 0.5),
                "efficiency_ratio_72": np.full(len(df), 0.4),
                "atr_zscore_100": np.zeros(len(df)),
                "trend_age_h1": np.ones(len(df)),
            },
            index=df.index,
        ),
    )
    monkeypatch.setitem(signal_engine.STRATEGY_SPECS["phase4_sniper"], "primary_fn", signal_engine.generate_ema_adx_signals)

    sig_blocked = signal_engine.generate_latest_signal(
        market_bundle=bundle,
        strategy="phase4_sniper",
        offline_news=True,
    )
    assert sig_blocked["signal"] == "HOLD"
    assert sig_blocked["d1_sell_guard"]["enabled"] is True
    assert sig_blocked["d1_sell_guard"]["is_blocked"] is True
    assert "D1-Trend SELL Guard" in sig_blocked["status_reason"]

    def _feat_d1_down(*args, **kwargs):
        df = orig_build_features(*args, **kwargs)
        df = df.copy()
        df["d1_ema_diff_atr"] = -0.85
        return df

    monkeypatch.setattr(signal_engine, "build_features", _feat_d1_down)
    sig_ok = signal_engine.generate_latest_signal(
        market_bundle=bundle,
        strategy="phase4_sniper",
        offline_news=True,
    )
    assert sig_ok["signal"] == "SELL"
    assert sig_ok["d1_sell_guard"]["is_blocked"] is False
    assert sig_ok["model_meta"]["ensemble_size"] == 10
