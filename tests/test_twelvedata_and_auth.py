"""Unit tests for TwelveData connector (weekend filter, synthetic volume, cache) and Dashboard Basic Auth."""

from __future__ import annotations

import base64
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from dashboard import app as dashboard_app
from src.features import build_features, get_feature_columns
from src.twelvedata_client import _parse_twelvedata_values, fetch_twelvedata_rates


def _make_td_values(periods: int, freq: str, start: str, base_price: float, with_volume: bool) -> list[dict]:
    rng = np.random.default_rng(7)
    times = pd.date_range(start=start, periods=periods, freq=freq, tz="UTC")
    closes = base_price * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=periods)))
    rows: list[dict] = []
    # Return newest-first like TwelveData API
    for dt, c in zip(reversed(times), reversed(closes)):
        row = {
            "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "open": f"{c * 0.9995:.5f}",
            "high": f"{c * 1.0010:.5f}",
            "low": f"{c * 0.9990:.5f}",
            "close": f"{c:.5f}",
        }
        if with_volume:
            row["volume"] = "150000"
        rows.append(row)
    return rows


def test_twelvedata_parsing_weekend_filter_and_features() -> None:
    """Verify TwelveData parser filters weekend flat bars, synthesizes tick_volume, and feeds build_features."""
    h1_vals = _make_td_values(650, "1h", "2026-10-20 00:00:00", 3600.0, with_volume=False)
    h4_vals = _make_td_values(260, "4h", "2026-09-25 00:00:00", 3600.0, with_volume=False)
    d1_vals = _make_td_values(130, "1D", "2026-06-01 00:00:00", 3600.0, with_volume=False)

    xau_h1 = _parse_twelvedata_values(h1_vals, "XAUUSD", "H1", drop_unclosed=False)
    xau_h4 = _parse_twelvedata_values(h4_vals, "XAUUSD", "H4", drop_unclosed=False)
    xau_d1 = _parse_twelvedata_values(d1_vals, "XAUUSD", "D1", drop_unclosed=False)

    # Confirm Saturday (day_of_week == 5) bars are removed on H1/H4/D1
    assert (xau_h1["time"].dt.day_of_week == 5).sum() == 0
    assert (xau_h4["time"].dt.day_of_week == 5).sum() == 0
    assert (xau_d1["time"].dt.day_of_week >= 5).sum() == 0
    # Synthetic tick_volume must be positive
    assert (xau_h1["tick_volume"] > 0.0).all()

    intermarket = {}
    for idx, sym in enumerate(config.INTERMARKET_SYMBOLS):
        vals = _make_td_values(650, "1h", "2026-10-20 00:00:00", 100.0 + idx * 5, with_volume=(sym == "US500"))
        intermarket[sym] = _parse_twelvedata_values(vals, sym, "H1", drop_unclosed=False)

    feat_df = build_features(xau_h1, xau_h4, xau_d1, intermarket, drop_na=True)
    assert len(feat_df) > 100
    assert not feat_df[get_feature_columns(feat_df)].isna().any().any()


def test_twelvedata_disk_cache_prevents_redundant_calls(tmp_path: Path, monkeypatch) -> None:
    """Second call inside the same UTC hour must hit disk cache with zero network requests."""
    calls = {"count": 0}
    sample_vals = _make_td_values(40, "1h", "2026-11-26 00:00:00", 3600.0, with_volume=False)

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps({"status": "ok", "values": sample_vals}).encode("utf-8")

    def fake_urlopen(req, timeout=15):
        calls["count"] += 1
        return _FakeResp()

    monkeypatch.setattr("src.twelvedata_client.urllib.request.urlopen", fake_urlopen)

    df1 = fetch_twelvedata_rates("XAUUSD", "H1", 20, drop_unclosed=False, api_key="testkey", cache_dir=tmp_path)
    df2 = fetch_twelvedata_rates("XAUUSD", "H1", 20, drop_unclosed=False, api_key="testkey", cache_dir=tmp_path)
    assert calls["count"] == 1
    assert len(df1) == 20
    assert len(df2) == 20


def test_dashboard_basic_auth_middleware(monkeypatch) -> None:
    """Verify HTTP Basic Auth protects routes when configured and allows valid credentials."""
    monkeypatch.setattr(config, "DASHBOARD_USER", "deskadmin")
    monkeypatch.setattr(config, "DASHBOARD_PASSWORD", "s3cr3tPass!")

    client = TestClient(dashboard_app.app)
    r_unauth = client.get("/")
    assert r_unauth.status_code == 401
    assert "Basic" in r_unauth.headers.get("www-authenticate", "")

    bad_tok = base64.b64encode(b"deskadmin:wrong").decode("ascii")
    r_bad = client.get("/", headers={"Authorization": f"Basic {bad_tok}"})
    assert r_bad.status_code == 401

    ok_tok = base64.b64encode(b"deskadmin:s3cr3tPass!").decode("ascii")
    r_ok = client.get("/", headers={"Authorization": f"Basic {ok_tok}"})
    assert r_ok.status_code == 200
    assert "XAUUSD AI Terminal" in r_ok.text
