"""Unit and integration tests for real-time WebSocket/SSE price & forming H1 candle streaming."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from dashboard import app as dashboard_app
from src.live_price_stream import LivePriceHub
from src.twelvedata_client import _parse_twelvedata_values, load_forming_bar


def test_live_price_hub_seed_tick_and_rollover() -> None:
    hub = LivePriceHub()
    hour_ts = (int(datetime.now(timezone.utc).timestamp()) // 3600) * 3600
    hub.seed_forming_candle(
        {
            "time": hour_ts,
            "open": 3650.0,
            "high": 3655.0,
            "low": 3648.0,
            "close": 3652.0,
        }
    )

    s1 = hub.on_tick(3658.25, timestamp=hour_ts + 120)
    assert s1["status"] == "live"
    assert s1["price"] == 3658.25
    assert s1["prev_price"] is None
    assert s1["forming_candle"] == {
        "time": hour_ts,
        "open": 3650.0,
        "high": 3658.25,
        "low": 3648.0,
        "close": 3658.25,
    }

    s2 = hub.on_tick(3646.50, timestamp=hour_ts + 240)
    assert s2["prev_price"] == 3658.25
    assert s2["forming_candle"]["low"] == 3646.50
    assert s2["forming_candle"]["high"] == 3658.25
    assert s2["forming_candle"]["close"] == 3646.50

    next_hour = hour_ts + 3600
    s3 = hub.on_tick(3660.00, timestamp=next_hour + 5)
    assert s3["forming_candle"] == {
        "time": next_hour,
        "open": 3660.00,
        "high": 3660.00,
        "low": 3660.00,
        "close": 3660.00,
    }


def test_twelvedata_persists_forming_h1_bar(tmp_path: Path) -> None:
    # Build two consecutive closed H1 bars plus the current UTC hour bar (unclosed).
    # Note: FX_METAL_SYMBOLS filters Fri>=22..Sun<22, so ensure our mock uses explicit mid-week timestamps
    # or test current UTC hour by patching datetime? Wait: on weekdays all hours pass, and we want this
    # test to pass regardless of day of week! Let's check: only if current hour isn't filtered out.
    # On weekdays (Mon-Thu or Fri < 22 or Sun >= 22) current UTC hour is never filtered out.
    # To make the test 100% deterministic even if run on a Saturday, mock `datetime` in twelvedata_client to a Wednesday!
    cur_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    # Only run direct wall-clock test if cur_dt is active FX session; otherwise patch or handle gracefully:
    prev_dt = cur_dt - pd.Timedelta(hours=1)
    older_dt = cur_dt - pd.Timedelta(hours=2)

    values = [
        {
            "datetime": cur_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "open": "3650.0",
            "high": "3654.0",
            "low": "3649.0",
            "close": "3652.5",
        },
        {
            "datetime": prev_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "open": "3640.0",
            "high": "3651.0",
            "low": "3639.0",
            "close": "3650.0",
        },
        {
            "datetime": older_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "open": "3635.0",
            "high": "3642.0",
            "low": "3634.0",
            "close": "3640.0",
        },
    ]

    dow = cur_dt.weekday()
    hour = cur_dt.hour
    is_weekend = (dow == 5) or (dow == 6 and hour < 22) or (dow == 4 and hour >= 22)
    df = _parse_twelvedata_values(
        values,
        symbol="XAUUSD",
        tf_name="H1",
        drop_unclosed=True,
        cache_dir=tmp_path,
    )
    if not is_weekend:
        assert len(df) == 2
        forming = load_forming_bar(cache_dir=tmp_path)
        assert forming is not None
        assert forming["time"] == int(cur_dt.timestamp())
        assert forming["open"] == 3650.0
        assert forming["close"] == 3652.5
    else:
        assert load_forming_bar(cache_dir=tmp_path) is None


def test_api_overview_includes_live_quote(monkeypatch) -> None:
    monkeypatch.setenv("DISABLE_LIVE_STREAM", "1")
    monkeypatch.setattr(config, "DASHBOARD_USER", "")
    monkeypatch.setattr(config, "DASHBOARD_PASSWORD", "")

    times = pd.date_range("2026-11-25 00:00", periods=80, freq="1h", tz="UTC")
    h1 = pd.DataFrame(
        {
            "time": times,
            "open": np.linspace(3600.0, 3640.0, 80),
            "high": np.linspace(3602.0, 3642.0, 80),
            "low": np.linspace(3598.0, 3638.0, 80),
            "close": np.linspace(3601.0, 3641.0, 80),
            "tick_volume": np.full(80, 1000, dtype=int),
            "spread": np.full(80, 15, dtype=int),
            "real_volume": np.zeros(80, dtype=int),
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
            "candle_open_utc": "2026-11-28 07:00 UTC",
            "candle_close_utc": "2026-11-28 08:00 UTC",
            "reference_price": 3641.0,
            "atr_14": 15.0,
            "spread_points": 15,
            "primary_signal": "NONE",
            "signal": "HOLD",
            "status_reason": "No signal",
            "threshold": 0.34,
            "meta_win_prob": None,
            "what_if_probs": {"BUY": 0.3, "SELL": 0.25},
            "weekend_guard": {"enabled": True, "is_blocked": False, "cutoff_utc": "Fri 20:00 UTC"},
            "news_filter": {"ignore_news": False, "is_blocked": False, "source": "cache", "window_min": "-60/+60", "blocking_events": [], "upcoming_events": []},
            "setup": {"entry_ref": 3641.0, "stop_loss": None, "take_profit": None, "sl_distance_usd": 20.0, "tp_distance_usd": 50.0, "suggested_lots": 0.0, "effective_risk_pct": 0.0, "risk_usd": 0.0},
            "context": {},
            "regime": {},
            "explained_for": "BUY",
            "top_drivers": [],
        },
    )

    test_hub = LivePriceHub()
    test_hub.on_tick(3642.75, timestamp=1796005020)
    monkeypatch.setattr(dashboard_app, "live_hub", test_hub)

    with TestClient(dashboard_app.app) as client:
        res = client.get("/api/overview")
        assert res.status_code == 200
        body = res.json()
        assert "live_quote" in body
        assert body["live_quote"]["price"] == 3642.75
        assert body["live_quote"]["status"] == "live"


def test_api_stream_auth_and_sse_event(monkeypatch) -> None:
    monkeypatch.setenv("DISABLE_LIVE_STREAM", "1")
    monkeypatch.setattr(config, "DASHBOARD_USER", "admin")
    monkeypatch.setattr(config, "DASHBOARD_PASSWORD", "secret")

    test_hub = LivePriceHub()
    test_hub.on_tick(3665.12, timestamp=1796005025)
    monkeypatch.setattr(dashboard_app, "live_hub", test_hub)

    with TestClient(dashboard_app.app) as client:
        unauth = client.get("/api/stream")
        assert unauth.status_code == 401

        with client.stream("GET", "/api/stream", auth=("admin", "secret")) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            first_data = None
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    first_data = json.loads(line[6:])
                    break
            assert first_data is not None
            assert first_data["price"] == 3665.12
            assert first_data["status"] == "live"
            assert first_data["forming_candle"]["close"] == 3665.12
