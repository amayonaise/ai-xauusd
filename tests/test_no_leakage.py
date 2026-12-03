"""Unit tests for strict causality (zero look-ahead bias), labeling, news filter, backtester, and paper trader."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.backtester import run_backtest
from src.features import build_features, get_feature_columns
from src.labeling import create_meta_labels, create_triple_barrier_labels
from src.news_filter import evaluate_news_blackout
from src.paper_trader import PaperTrader
from src.primary_strategy import (
    build_ema_meta_features,
    build_mean_reversion_meta_features,
    build_meta_features,
    build_session_breakout_meta_features,
    build_trend_pullback_meta_features,
    generate_ema_adx_signals,
    generate_mean_reversion_signals,
    generate_primary_signals,
    generate_session_breakout_signals,
    generate_trend_pullback_signals,
)


def _make_synthetic_ohlcv(
    start: str,
    periods: int,
    freq: str,
    seed: int,
    base_price: float = 2500.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range(start=start, periods=periods, freq=freq, tz="UTC").astype("datetime64[ns, UTC]")
    returns = rng.normal(0.0, 0.002, size=periods)
    close = base_price * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = base_price
    spread_w = np.abs(rng.normal(0.001, 0.0005, size=periods)) * base_price
    high = np.maximum(open_, close) + spread_w
    low = np.minimum(open_, close) - spread_w
    return pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(500, 5000, size=periods),
            "spread": np.full(periods, 20, dtype=int),
            "real_volume": np.zeros(periods, dtype=int),
        }
    )


def _perturb_after_cutoff(df: pd.DataFrame, t_cut: pd.Timestamp, close_hours: int) -> pd.DataFrame:
    out = df.copy()
    close_t = out["time"] + pd.Timedelta(hours=close_hours)
    mask = close_t > (t_cut + pd.Timedelta(hours=1))
    for col in ("open", "high", "low", "close"):
        out.loc[mask, col] = out.loc[mask, col] * 3.5 + 1234.0
    out.loc[mask, "tick_volume"] = out.loc[mask, "tick_volume"] * 50
    return out


def test_features_strictly_causal() -> None:
    """Perturbing H1/H4/D1/intermarket bars after T_cut must not change any feature at time <= T_cut."""
    h1 = _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=1, base_price=2400.0)
    h4 = _make_synthetic_ohlcv("2023-10-01", 400, "4h", seed=2, base_price=2400.0)
    d1 = _make_synthetic_ohlcv("2023-01-01", 450, "1D", seed=3, base_price=2400.0)
    intermarket = {
        sym: _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=10 + idx, base_price=100.0 + idx)
        for idx, sym in enumerate(config.INTERMARKET_SYMBOLS)
    }

    baseline = build_features(h1, h4, d1, intermarket, drop_na=False)
    feature_cols = get_feature_columns(baseline)
    t_cut = h1["time"].iloc[650]

    h1_pert = _perturb_after_cutoff(h1, t_cut, close_hours=1)
    h4_pert = _perturb_after_cutoff(h4, t_cut, close_hours=4)
    d1_pert = _perturb_after_cutoff(d1, t_cut, close_hours=24)
    intermarket_pert = {sym: _perturb_after_cutoff(df, t_cut, close_hours=1) for sym, df in intermarket.items()}

    perturbed = build_features(h1_pert, h4_pert, d1_pert, intermarket_pert, drop_na=False)

    base_slice = baseline.loc[baseline["time"] <= t_cut, feature_cols].to_numpy(dtype=float)
    pert_slice = perturbed.loc[perturbed["time"] <= t_cut, feature_cols].to_numpy(dtype=float)

    assert base_slice.shape == pert_slice.shape
    assert np.allclose(base_slice, pert_slice, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_meta_features_strictly_causal() -> None:
    """Perturbing bars after T_cut must not change Phase 2 primary signals or meta-features at time <= T_cut."""
    h1 = _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=11, base_price=2400.0)
    h4 = _make_synthetic_ohlcv("2023-10-01", 400, "4h", seed=12, base_price=2400.0)
    d1 = _make_synthetic_ohlcv("2023-01-01", 450, "1D", seed=13, base_price=2400.0)
    intermarket = {
        sym: _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=20 + idx, base_price=100.0 + idx)
        for idx, sym in enumerate(config.INTERMARKET_SYMBOLS)
    }

    t_cut = h1["time"].iloc[650]
    base_feat = build_features(h1, h4, d1, intermarket, drop_na=False)
    base_prim = generate_primary_signals(base_feat)
    base_meta, meta_cols = build_meta_features(base_feat, base_prim)

    pert_feat = build_features(
        _perturb_after_cutoff(h1, t_cut, 1),
        _perturb_after_cutoff(h4, t_cut, 4),
        _perturb_after_cutoff(d1, t_cut, 24),
        {sym: _perturb_after_cutoff(df, t_cut, 1) for sym, df in intermarket.items()},
        drop_na=False,
    )
    pert_prim = generate_primary_signals(pert_feat)
    pert_meta, _ = build_meta_features(pert_feat, pert_prim)

    mask = base_feat["time"] <= t_cut
    assert np.array_equal(
        base_prim.loc[mask, "primary_side"].to_numpy(),
        pert_prim.loc[mask, "primary_side"].to_numpy(),
    )
    assert np.allclose(
        base_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        pert_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_phase3_ema_meta_features_strictly_causal() -> None:
    """Perturbing bars after T_cut must not change Phase 3 EMA+ADX signals or meta-features at time <= T_cut."""
    h1 = _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=31, base_price=2400.0)
    h4 = _make_synthetic_ohlcv("2023-10-01", 400, "4h", seed=32, base_price=2400.0)
    d1 = _make_synthetic_ohlcv("2023-01-01", 450, "1D", seed=33, base_price=2400.0)
    intermarket = {
        sym: _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=40 + idx, base_price=100.0 + idx)
        for idx, sym in enumerate(config.INTERMARKET_SYMBOLS)
    }

    t_cut = h1["time"].iloc[650]
    base_feat = build_features(h1, h4, d1, intermarket, drop_na=False)
    base_prim = generate_ema_adx_signals(base_feat)
    base_meta, meta_cols = build_ema_meta_features(base_feat, base_prim)

    pert_feat = build_features(
        _perturb_after_cutoff(h1, t_cut, 1),
        _perturb_after_cutoff(h4, t_cut, 4),
        _perturb_after_cutoff(d1, t_cut, 24),
        {sym: _perturb_after_cutoff(df, t_cut, 1) for sym, df in intermarket.items()},
        drop_na=False,
    )
    pert_prim = generate_ema_adx_signals(pert_feat)
    pert_meta, _ = build_ema_meta_features(pert_feat, pert_prim)

    mask = base_feat["time"] <= t_cut
    assert np.array_equal(
        base_prim.loc[mask, "primary_side"].to_numpy(),
        pert_prim.loc[mask, "primary_side"].to_numpy(),
    )
    assert np.allclose(
        base_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        pert_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_mean_reversion_meta_features_strictly_causal() -> None:
    """Perturbing bars after T_cut must not change Mean-Reversion H1 signals or meta-features at time <= T_cut."""
    h1 = _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=51, base_price=2400.0)
    h4 = _make_synthetic_ohlcv("2023-10-01", 400, "4h", seed=52, base_price=2400.0)
    d1 = _make_synthetic_ohlcv("2023-01-01", 450, "1D", seed=53, base_price=2400.0)
    intermarket = {
        sym: _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=60 + idx, base_price=100.0 + idx)
        for idx, sym in enumerate(config.INTERMARKET_SYMBOLS)
    }

    t_cut = h1["time"].iloc[650]
    base_feat = build_features(h1, h4, d1, intermarket, drop_na=False)
    base_prim = generate_mean_reversion_signals(base_feat)
    base_meta, meta_cols = build_mean_reversion_meta_features(base_feat, base_prim)

    pert_feat = build_features(
        _perturb_after_cutoff(h1, t_cut, 1),
        _perturb_after_cutoff(h4, t_cut, 4),
        _perturb_after_cutoff(d1, t_cut, 24),
        {sym: _perturb_after_cutoff(df, t_cut, 1) for sym, df in intermarket.items()},
        drop_na=False,
    )
    pert_prim = generate_mean_reversion_signals(pert_feat)
    pert_meta, _ = build_mean_reversion_meta_features(pert_feat, pert_prim)

    mask = base_feat["time"] <= t_cut
    assert np.array_equal(
        base_prim.loc[mask, "primary_side"].to_numpy(),
        pert_prim.loc[mask, "primary_side"].to_numpy(),
    )
    assert np.allclose(
        base_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        pert_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_session_breakout_meta_features_strictly_causal() -> None:
    """Perturbing bars after T_cut must not change Session Breakout signals or meta-features at time <= T_cut."""
    h1 = _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=71, base_price=2400.0)
    h4 = _make_synthetic_ohlcv("2023-10-01", 400, "4h", seed=72, base_price=2400.0)
    d1 = _make_synthetic_ohlcv("2023-01-01", 450, "1D", seed=73, base_price=2400.0)
    intermarket = {
        sym: _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=80 + idx, base_price=100.0 + idx)
        for idx, sym in enumerate(config.INTERMARKET_SYMBOLS)
    }

    t_cut = h1["time"].iloc[650]
    base_feat = build_features(h1, h4, d1, intermarket, drop_na=False)
    base_prim = generate_session_breakout_signals(base_feat)
    base_meta, meta_cols = build_session_breakout_meta_features(base_feat, base_prim)

    pert_feat = build_features(
        _perturb_after_cutoff(h1, t_cut, 1),
        _perturb_after_cutoff(h4, t_cut, 4),
        _perturb_after_cutoff(d1, t_cut, 24),
        {sym: _perturb_after_cutoff(df, t_cut, 1) for sym, df in intermarket.items()},
        drop_na=False,
    )
    pert_prim = generate_session_breakout_signals(pert_feat)
    pert_meta, _ = build_session_breakout_meta_features(pert_feat, pert_prim)

    mask = base_feat["time"] <= t_cut
    assert np.array_equal(
        base_prim.loc[mask, "primary_side"].to_numpy(),
        pert_prim.loc[mask, "primary_side"].to_numpy(),
    )
    assert np.allclose(
        base_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        pert_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_trend_pullback_meta_features_strictly_causal() -> None:
    """Perturbing bars after T_cut must not change Trend-Pullback signals or meta-features at time <= T_cut."""
    h1 = _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=91, base_price=2400.0)
    h4 = _make_synthetic_ohlcv("2023-10-01", 400, "4h", seed=92, base_price=2400.0)
    d1 = _make_synthetic_ohlcv("2023-01-01", 450, "1D", seed=93, base_price=2400.0)
    intermarket = {
        sym: _make_synthetic_ohlcv("2024-01-01", 900, "1h", seed=100 + idx, base_price=100.0 + idx)
        for idx, sym in enumerate(config.INTERMARKET_SYMBOLS)
    }

    t_cut = h1["time"].iloc[650]
    base_feat = build_features(h1, h4, d1, intermarket, drop_na=False)
    base_prim = generate_trend_pullback_signals(base_feat)
    base_meta, meta_cols = build_trend_pullback_meta_features(base_feat, base_prim)

    pert_feat = build_features(
        _perturb_after_cutoff(h1, t_cut, 1),
        _perturb_after_cutoff(h4, t_cut, 4),
        _perturb_after_cutoff(d1, t_cut, 24),
        {sym: _perturb_after_cutoff(df, t_cut, 1) for sym, df in intermarket.items()},
        drop_na=False,
    )
    pert_prim = generate_trend_pullback_signals(pert_feat)
    pert_meta, _ = build_trend_pullback_meta_features(pert_feat, pert_prim)

    mask = base_feat["time"] <= t_cut
    assert np.array_equal(
        base_prim.loc[mask, "primary_side"].to_numpy(),
        pert_prim.loc[mask, "primary_side"].to_numpy(),
    )
    assert np.allclose(
        base_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        pert_meta.loc[mask, meta_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_triple_barrier_labels() -> None:
    """Verify BUY, SELL, timeout HOLD, and conservative same-bar SL+TP tie-break."""
    times = pd.date_range("2025-01-01", periods=10, freq="1h", tz="UTC")
    opens =  [100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    highs =  [101, 120, 101, 102, 101, 125, 101, 105, 105, 101]
    lows =   [ 99,  98,  99,  80,  99,  75,  99,  95,  95,  99]
    closes = [100, 118, 100,  82, 100, 100, 100, 102, 101, 100]
    atrs =   [10.0] * 10

    df = pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "atr_14": atrs,
        }
    )
    labels = create_triple_barrier_labels(df, horizon=2, tp_mult=1.8, sl_mult=1.2)
    assert labels.iloc[0] == 1.0
    assert labels.iloc[2] == 2.0
    assert labels.iloc[4] == 0.0
    assert labels.iloc[6] == 0.0
    assert pd.isna(labels.iloc[8])
    assert pd.isna(labels.iloc[9])


def test_meta_labeling_correctness() -> None:
    """Verify binary meta-labels (1 on net-positive TP, 0 on SL or negative timeout, NaN on non-signal)."""
    times = pd.date_range("2025-01-01", periods=9, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":   [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "high":   [101.0, 140.0, 101.0, 116.0, 101.0, 102.0, 101.0, 101.0, 101.0],
            "low":    [ 99.0,  99.0,  99.0,  99.0,  99.0,  98.0,  98.0,  99.0,  99.0],
            "close":  [100.0, 138.0, 100.0, 114.0, 100.0, 100.0,  99.0, 100.0, 100.0],
            "spread": [20] * 9,
            "atr_14": [10.0] * 9,
        }
    )
    primary_side = np.array([1, 0, -1, 0, 1, 0, 0, 1, -1])
    res = create_meta_labels(
        df,
        primary_side,
        horizon=2,
        tp_mult=3.6,
        sl_mult=1.5,
        min_spread_usd=0.20,
        slippage_per_side=0.10,
    )
    assert res["meta_label"].iloc[0] == 1.0
    assert res["meta_r_mult"].iloc[0] > 2.0
    assert pd.isna(res["meta_label"].iloc[1])
    assert res["meta_label"].iloc[2] == 0.0
    assert res["meta_r_mult"].iloc[2] < -1.0
    assert res["meta_label"].iloc[4] == 0.0
    assert pd.isna(res["meta_label"].iloc[7])
    assert pd.isna(res["meta_label"].iloc[8])


def test_backtester_mechanics() -> None:
    """Verify next-bar open entry, spread+slippage friction, and conservative SL-first tie-break."""
    times = pd.date_range("2025-01-01", periods=6, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":   [2000.0, 2005.0, 2010.0, 2015.0, 2020.0, 2020.0],
            "high":   [2002.0, 2030.0, 2012.0, 2035.0, 2022.0, 2022.0],
            "low":    [1998.0, 2004.0, 2008.0, 1995.0, 2018.0, 2018.0],
            "close":  [2001.0, 2025.0, 2011.0, 2010.0, 2021.0, 2021.0],
            "spread": [20, 20, 20, 20, 20, 20],
            "atr_14": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        }
    )
    probs = np.array(
        [
            [0.1, 0.8, 0.1],
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.9, 0.05, 0.05],
            [0.9, 0.05, 0.05],
            [0.9, 0.05, 0.05],
        ]
    )

    res = run_backtest(
        df,
        probs,
        threshold=0.5,
        initial_equity=10_000.0,
        risk_per_trade=0.01,
        horizon=4,
        tp_mult=1.8,
        sl_mult=1.2,
        min_spread_usd=0.20,
        slippage_per_side=0.10,
    )
    trades = res.trades_df
    assert len(trades) == 2
    assert trades.iloc[0]["exit_reason"] == "TP"
    assert np.isclose(trades.iloc[0]["entry_price"], 2005.20)
    assert np.isclose(trades.iloc[0]["exit_price"], 2022.80)
    assert trades.iloc[1]["exit_reason"] == "SL"
    assert trades.iloc[1]["pnl_usd"] < 0.0


def test_news_filter_blackout_window() -> None:
    """Verify High-impact USD news blocks within [-60m, +60m] and ignores Low/non-USD or outside window."""
    events = [
        {
            "datetime_utc": datetime(2026, 12, 4, 13, 30, tzinfo=timezone.utc),
            "currency": "USD",
            "impact": "High",
            "title": "Non-Farm Employment Change",
        },
        {
            "datetime_utc": datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc),
            "currency": "EUR",
            "impact": "High",
            "title": "EUR Event",
        },
        {
            "datetime_utc": datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc),
            "currency": "USD",
            "impact": "Low",
            "title": "Minor USD Speech",
        },
    ]

    # 30m before NFP -> blocked
    r_before = evaluate_news_blackout(events, datetime(2026, 12, 4, 13, 0, tzinfo=timezone.utc), 60, 60)
    assert r_before["is_blocked"] is True
    assert r_before["blocking_events"][0]["title"] == "Non-Farm Employment Change"

    # 45m after NFP -> blocked
    r_after = evaluate_news_blackout(events, datetime(2026, 12, 4, 14, 15, tzinfo=timezone.utc), 60, 60)
    assert r_after["is_blocked"] is True

    # 90m before NFP (at 12:00 UTC, during EUR High event) -> CLEAR for USD High!
    r_clear = evaluate_news_blackout(events, datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc), 60, 60)
    assert r_clear["is_blocked"] is False
    assert len(r_clear["upcoming_events"]) == 1

    # During Low-impact USD event -> CLEAR
    r_low = evaluate_news_blackout(events, datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc), 60, 60)
    assert r_low["is_blocked"] is False


def test_paper_trader_lifecycle(tmp_path: Path) -> None:
    """Verify SQLite idempotency, opening a paper trade, and closing it at TP on subsequent bars."""
    db_path = tmp_path / "test_paper.db"
    trader = PaperTrader(db_path=db_path, initial_equity=10_000.0, risk_pct=1.0, notify=False)

    sig_res = {
        "candle_open_utc": "2026-11-27 10:00 UTC",
        "candle_close_utc": "2026-11-27 11:00 UTC",
        "reference_price": 3600.0,
        "atr_14": 10.0,
        "primary_signal": "BUY",
        "signal": "BUY",
        "status_reason": "EMA+ADX Primary + Meta-AI Approved",
        "meta_win_prob": 0.42,
        "threshold": 0.34,
        "news_filter": {"is_blocked": False},
        "setup": {
            "entry_ref": 3600.0,
            "stop_loss": 3585.0,
            "take_profit": 3636.0,
            "max_horizon_hours": 48,
        },
    }

    first = trader.record_signal_and_maybe_open(sig_res, latest_spread_points=20)
    assert first["newly_logged"] is True
    assert first["action_taken"] == "OPENED_BUY"
    assert first["opened_trade"] is not None

    # Re-running on the same closed candle must be idempotent
    second = trader.record_signal_and_maybe_open(sig_res, latest_spread_points=20)
    assert second["newly_logged"] is False
    assert trader.get_status()["total_signal_logs"] == 1
    assert trader.get_status()["open_trade"] is not None

    # Feed subsequent closed H1 bars where bar 2 hits TP=3636.0
    bars = pd.DataFrame(
        {
            "time": pd.to_datetime(
                ["2026-11-27 11:00 UTC", "2026-11-27 12:00 UTC"],
                utc=True,
            ),
            "open": [3600.0, 3610.0],
            "high": [3612.0, 3640.0],
            "low": [3595.0, 3605.0],
            "close": [3610.0, 3638.0],
        }
    )
    closed = trader.update_open_trades(bars)
    assert len(closed) == 1
    assert closed[0]["exit_reason"] == "TP"
    assert closed[0]["pnl_usd"] > 0.0

    st = trader.get_status()
    assert st["open_trade"] is None
    assert st["closed_summary"]["closed_trades"] == 1
    assert st["current_equity"] > 10_000.0


def test_backtester_swap_and_weekend_close() -> None:
    """Verify overnight swap deduction, Friday >=20:00 UTC WEEKEND_CLOSE, and pre-weekend entry block."""
    # Friday 2026-11-27 17:00..22:00 UTC (day_of_week == 4) + Thursday 2026-11-26 22:00 -> Friday 02:00 UTC
    times_swap = pd.date_range("2026-11-26 22:00", periods=5, freq="1h", tz="UTC")
    df_swap = pd.DataFrame(
        {
            "time": times_swap,
            "open": [2000.0, 2000.0, 2000.0, 2000.0, 2000.0],
            "high": [2001.0, 2001.0, 2001.0, 2038.0, 2001.0],
            "low":  [1999.0, 1999.0, 1999.0, 1999.0, 1999.0],
            "close":[2000.0, 2000.0, 2000.0, 2036.0, 2000.0],
            "spread": [20] * 5,
            "atr_14": [10.0] * 5,
        }
    )
    probs_swap = np.array([[0.1, 0.8, 0.1]] + [[0.9, 0.05, 0.05]] * 4)
    res_no_swap = run_backtest(
        df_swap, probs_swap, threshold=0.5, horizon=4, tp_mult=3.6, sl_mult=1.5, swap_per_oz_per_night=0.0
    )
    res_with_swap = run_backtest(
        df_swap, probs_swap, threshold=0.5, horizon=4, tp_mult=3.6, sl_mult=1.5, swap_per_oz_per_night=0.15
    )
    t_s = res_with_swap.trades_df.iloc[0]
    assert t_s["nights_held"] == 1
    assert np.isclose(t_s["swap_usd"], 0.15 * t_s["units_oz"], atol=0.05)
    assert res_with_swap.trades_df.iloc[0]["pnl_usd"] < res_no_swap.trades_df.iloc[0]["pnl_usd"]

    # Friday 17:00..22:00 UTC:
    # Bar 0 (17:00) -> enters at Bar 1 (18:00), does not hit TP/SL -> Bar 3 (20:00) triggers WEEKEND_CLOSE!
    # Bar 3 (20:00) signal -> entry at Bar 4 (21:00) must be blocked by pre-weekend guard!
    times_fri = pd.date_range("2026-11-27 17:00", periods=6, freq="1h", tz="UTC")
    df_fri = pd.DataFrame(
        {
            "time": times_fri,
            "open":  [2000.0] * 6,
            "high":  [2002.0] * 6,
            "low":   [1998.0] * 6,
            "close": [2001.0, 2001.0, 2001.0, 2003.0, 2001.0, 2001.0],
            "spread": [20] * 6,
            "atr_14": [10.0] * 6,
        }
    )
    probs_fri = np.array(
        [
            [0.1, 0.8, 0.1],  # 17:00 -> opens at 18:00, closes at 20:00 WEEKEND_CLOSE
            [0.9, 0.05, 0.05],
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],  # 20:00 -> entry at 21:00 blocked!
            [0.9, 0.05, 0.05],
            [0.9, 0.05, 0.05],
        ]
    )
    res_fri = run_backtest(
        df_fri,
        probs_fri,
        threshold=0.5,
        horizon=10,
        tp_mult=3.6,
        sl_mult=1.5,
        close_before_weekend=True,
        friday_cutoff_utc=20,
    )
    assert len(res_fri.trades_df) == 1
    assert res_fri.trades_df.iloc[0]["exit_reason"] == "WEEKEND_CLOSE"
    assert pd.Timestamp(res_fri.trades_df.iloc[0]["exit_time"]).hour == 20


def test_prob_scaled_sizing() -> None:
    """Verify probability-scaled sizing scales linearly from 0.5x at threshold to 1.5x at threshold+0.12."""
    times = pd.date_range("2026-11-24 08:00", periods=8, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":  [2000.0] * 8,
            "high":  [2001.0, 2040.0, 2001.0, 2001.0, 2040.0, 2001.0, 2001.0, 2001.0],
            "low":   [1999.0, 1999.0, 1999.0, 1999.0, 1999.0, 1999.0, 1999.0, 1999.0],
            "close": [2000.0, 2036.0, 2000.0, 2000.0, 2036.0, 2000.0, 2000.0, 2000.0],
            "spread": [20] * 8,
            "atr_14": [10.0] * 8,
        }
    )
    # Trade 1 at bar 0: conf=0.30 (== threshold) -> 0.5% risk
    # Trade 2 at bar 3: conf=0.42 (== threshold + 0.12) -> 1.5% risk
    probs = np.array(
        [
            [0.70, 0.30, 0.00],
            [0.90, 0.05, 0.05],
            [0.90, 0.05, 0.05],
            [0.58, 0.42, 0.00],
            [0.90, 0.05, 0.05],
            [0.90, 0.05, 0.05],
            [0.90, 0.05, 0.05],
            [0.90, 0.05, 0.05],
        ]
    )
    res = run_backtest(
        df,
        probs,
        threshold=0.30,
        risk_per_trade=0.01,
        horizon=2,
        tp_mult=3.6,
        sl_mult=1.5,
        prob_sizing=True,
        prob_sizing_min_mult=0.5,
        prob_sizing_max_mult=1.5,
        prob_sizing_span=0.12,
    )
    assert len(res.trades_df) == 2
    assert np.isclose(res.trades_df.iloc[0]["risk_pct_used"], 0.5)
    assert np.isclose(res.trades_df.iloc[1]["risk_pct_used"], 1.5)
    assert res.trades_df.iloc[1]["units_oz"] > 2.5 * res.trades_df.iloc[0]["units_oz"]


def test_backtester_breakeven_stop() -> None:
    """Verify BE arms only after reaching trigger without same-bar SL/TP optimism."""
    # Case 1: Bar 1 reaches +1.8 ATR (2018.0) cleanly, Bar 2 pulls back to entry -> exits BE near 0R.
    times1 = pd.date_range("2026-11-24 08:00", periods=5, freq="1h", tz="UTC")
    df1 = pd.DataFrame(
        {
            "time": times1,
            "open":   [2000.0, 2000.0, 2010.0, 2000.0, 2000.0],
            "high":   [2001.0, 2019.0, 2012.0, 2001.0, 2001.0],
            "low":    [1999.0, 1995.0, 1998.0, 1999.0, 1999.0],
            "close":  [2000.0, 2015.0, 1999.0, 2000.0, 2000.0],
            "spread": [20] * 5,
            "atr_14": [10.0] * 5,
        }
    )
    probs1 = np.array([[0.1, 0.8, 0.1]] + [[0.9, 0.05, 0.05]] * 4)
    res1 = run_backtest(
        df1, probs1, threshold=0.5, horizon=4, tp_mult=3.6, sl_mult=1.5, be_trigger_atr=1.8
    )
    assert len(res1.trades_df) == 1
    assert res1.trades_df.iloc[0]["exit_reason"] == "BE"
    assert abs(float(res1.trades_df.iloc[0]["r_multiple"])) < 0.05

    # Case 2: Bar 1 hits BOTH SL (1985.0) and +1.8 ATR (2018.0) on same bar -> must take SL conservatively.
    df2 = pd.DataFrame(
        {
            "time": times1,
            "open":   [2000.0, 2000.0, 2000.0, 2000.0, 2000.0],
            "high":   [2001.0, 2020.0, 2001.0, 2001.0, 2001.0],
            "low":    [1999.0, 1984.0, 1999.0, 1999.0, 1999.0],
            "close":  [2000.0, 2010.0, 2000.0, 2000.0, 2000.0],
            "spread": [20] * 5,
            "atr_14": [10.0] * 5,
        }
    )
    res2 = run_backtest(
        df2, probs1, threshold=0.5, horizon=4, tp_mult=3.6, sl_mult=1.5, be_trigger_atr=1.8
    )
    assert len(res2.trades_df) == 1
    assert res2.trades_df.iloc[0]["exit_reason"] == "SL"


def test_bagged_temp_meta_model_and_joblib_roundtrip(tmp_path: Path) -> None:
    """Verify 10-seed ensemble averaging, causal temperature scaling, SHAP, and joblib persistence."""
    import joblib
    import lightgbm as lgb
    from src.model import BaggedTempLightGBMMetaModel

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(240, 6)), columns=[f"f{i}" for i in range(6)])
    y = (X["f0"] + 0.5 * X["f1"] > 0.0).astype(int).to_numpy()

    fitted = []
    for sd in (42, 101, 202):
        clf = lgb.LGBMClassifier(n_estimators=20, max_depth=3, learning_rate=0.05, random_state=sd, verbose=-1)
        clf.fit(X, y)
        fitted.append(clf)

    bag_raw = BaggedTempLightGBMMetaModel(models=fitted, temperature=1.0, seeds=[42, 101, 202])
    bag_sharp = BaggedTempLightGBMMetaModel(models=fitted, temperature=0.35, seeds=[42, 101, 202])

    p_raw = bag_raw.predict_raw_proba_win(X.iloc[:10])
    p_sharp = bag_sharp.predict_proba_win(X.iloc[:10])
    assert np.all((p_raw > 0.0) & (p_raw < 1.0))
    # Temperature < 1 pushes probabilities monotonically further from 0.50 while preserving ordering
    assert np.all(np.abs(p_sharp - 0.5) >= np.abs(p_raw - 0.5) - 1e-9)
    assert np.all((p_sharp >= 0.5) == (p_raw >= 0.5))

    shap_avg = bag_sharp.mean_shap_contrib(X.iloc[:1])
    assert shap_avg.shape == (1, 7)

    out_path = tmp_path / "bag42_test.joblib"
    joblib.dump(bag_sharp, out_path)
    reloaded = joblib.load(out_path)
    assert np.allclose(reloaded.predict_proba_win(X.iloc[:10]), p_sharp)

