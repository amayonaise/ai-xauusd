"""Unit tests for Gmail SMTP notification logic and /api/notify/test endpoint."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from dashboard import app as dashboard_app
from src import email_notifier


def _set_smtp_cfg(monkeypatch) -> None:
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setattr(config, "SMTP_PORT", 465)
    monkeypatch.setattr(config, "SMTP_USER", "sender@gmail.com")
    monkeypatch.setattr(config, "SMTP_APP_PASSWORD", "abcd efgh ijkl mnop")
    monkeypatch.setattr(config, "NOTIFY_EMAIL_TO", "target@gmail.com")
    monkeypatch.setattr(config, "DASHBOARD_PUBLIC_URL", "http://169.40.151.27:8000")


def _sample_signal(sig: str = "BUY") -> dict:
    return {
        "phase": 4.0,
        "strategy": "phase4",
        "strategy_label": "Phase 4 R-Weighted Trend (EMA+ADX MTF)",
        "candle_open_utc": "2026-11-30 03:00 UTC",
        "reference_price": 3672.48,
        "atr_14": 18.5,
        "signal": sig,
        "threshold": 0.50,
        "meta_win_prob": 0.532 if sig != "HOLD" else None,
        "setup": {
            "stop_loss": 3644.73,
            "take_profit": 3739.08,
            "sl_distance_usd": 27.75,
            "tp_distance_usd": 66.6,
            "suggested_lots": 0.04,
            "effective_risk_pct": 1.13,
            "risk_usd": 113.0,
        },
        "top_drivers": [
            {"feature": "aligned_d1_trend", "value": 1.45, "shap_contrib": 0.12},
        ],
    }


def test_notify_signal_skips_hold_and_duplicates(monkeypatch) -> None:
    _set_smtp_cfg(monkeypatch)
    sent_calls: list[dict] = []
    monkeypatch.setattr(email_notifier, "send_email", lambda **kw: sent_calls.append(kw) or {"sent": True})

    res_hold = email_notifier.notify_signal(_sample_signal("HOLD"), {"newly_logged": True, "action_taken": "HOLD"})
    assert res_hold == {"sent": False, "reason": "hold_signal"}

    res_dup = email_notifier.notify_signal(_sample_signal("BUY"), {"newly_logged": False, "action_taken": "DUPLICATE_CANDLE"})
    assert res_dup == {"sent": False, "reason": "duplicate_candle"}
    assert sent_calls == []


def test_notify_signal_sends_ssl_email_and_handles_errors(monkeypatch) -> None:
    _set_smtp_cfg(monkeypatch)
    fake_smtp = MagicMock()
    ctx_mgr = MagicMock()
    ctx_mgr.__enter__.return_value = fake_smtp
    ctx_mgr.__exit__.return_value = False
    monkeypatch.setattr(email_notifier.smtplib, "SMTP_SSL", lambda *a, **kw: ctx_mgr)

    res = email_notifier.notify_signal(
        _sample_signal("BUY"),
        {"newly_logged": True, "action_taken": "OPENED_BUY"},
    )
    assert res["sent"] is True
    assert res["to"] == "target@gmail.com"
    fake_smtp.login.assert_called_once_with("sender@gmail.com", "abcdefghijklmnop")
    fake_smtp.send_message.assert_called_once()
    sent_msg = fake_smtp.send_message.call_args[0][0]
    assert "BUY" in sent_msg["Subject"]
    assert "3644.73" in sent_msg.get_body(preferencelist=("plain",)).get_content()

    # Verify SMTP exception never crashes the caller
    def _boom(*args, **kwargs):
        raise OSError("network unreachable")

    monkeypatch.setattr(email_notifier.smtplib, "SMTP_SSL", _boom)
    monkeypatch.setattr(email_notifier.smtplib, "SMTP", _boom)
    err_res = email_notifier.notify_signal(
        _sample_signal("SELL"),
        {"newly_logged": True, "action_taken": "OPENED_SELL"},
    )
    assert err_res["sent"] is False
    assert "network unreachable" in err_res["reason"]


def test_notify_closed_trade_sends_summary(monkeypatch) -> None:
    _set_smtp_cfg(monkeypatch)
    captured: list[dict] = []
    monkeypatch.setattr(email_notifier, "send_email", lambda **kw: captured.append(kw) or {"sent": True})

    res = email_notifier.notify_closed_trade(
        {
            "side": "BUY",
            "exit_reason": "TP",
            "eff_entry_price": 3650.0,
            "eff_exit_price": 3710.0,
            "exit_time_utc": "2026-11-30 08:00 UTC",
            "pnl_usd": 240.0,
            "r_multiple": 2.4,
        },
        current_equity=10240.0,
    )
    assert res["sent"] is True
    assert "TP" in captured[0]["subject"]
    assert "$10240.00" in captured[0]["body_text"]


def test_api_notify_test_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(config, "DASHBOARD_USER", "")
    monkeypatch.setattr(config, "DASHBOARD_PASSWORD", "")
    _set_smtp_cfg(monkeypatch)
    monkeypatch.setattr(
        dashboard_app,
        "send_test_email",
        lambda: {"sent": True, "to": "target@gmail.com", "port": 465},
    )

    client = TestClient(dashboard_app.app)
    res = client.post("/api/notify/test")
    assert res.status_code == 200
    assert res.json()["ok"] is True
    assert res.json()["result"]["sent"] is True
