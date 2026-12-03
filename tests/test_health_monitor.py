"""Unit tests for Lapis 1 Model Health Monitor, alert deduplication, email alerts, and /api/health."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from dashboard import app as dashboard_app
from src import email_notifier, health_monitor
from src.paper_trader import PaperTrader


def _write_fake_report(tmp_path: Path, generated_at_utc: str = "2026-12-01 00:00:00 UTC") -> Path:
    rp = tmp_path / "report.json"
    rp.write_text(json.dumps({"generated_at_utc": generated_at_utc}), encoding="utf-8")
    return rp


def _make_trades(pnls: list[float], start_eq: float = 10_000.0) -> tuple[list[dict], float]:
    eq = start_eq
    trades: list[dict] = []
    for idx, pnl in enumerate(pnls, start=1):
        eq = max(0.0, eq + pnl)
        trades.append({"id": idx, "pnl_usd": pnl, "equity_after": eq})
    return trades, eq


def _set_smtp_cfg(monkeypatch) -> None:
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setattr(config, "SMTP_PORT", 465)
    monkeypatch.setattr(config, "SMTP_USER", "sender@gmail.com")
    monkeypatch.setattr(config, "SMTP_APP_PASSWORD", "abcd efgh ijkl mnop")
    monkeypatch.setattr(config, "NOTIFY_EMAIL_TO", "target@gmail.com")
    monkeypatch.setattr(config, "DASHBOARD_PUBLIC_URL", "http://169.40.151.27:8000")


def test_health_healthy_and_warmup(tmp_path: Path) -> None:
    rp = _write_fake_report(tmp_path, "2026-12-01 00:00:00 UTC")
    trades, eq = _make_trades([240.0, -100.0, 220.0, -90.0])
    now_dt = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)

    h = health_monitor.evaluate_model_health(
        closed_trades=trades,
        recent_atrs=[19.5, 20.5],
        initial_equity=10_000.0,
        current_equity=eq,
        report_path=rp,
        now_utc=now_dt,
    )
    assert h["status"] == "HEALTHY"
    assert h["status_label"] == "Model Sehat"
    assert h["rolling_ready"] is False
    assert h["rolling_sample_count"] == 4
    assert h["current_loss_streak"] == 1
    assert h["triggers"] == []
    assert h["alert_fingerprint"] == ""


def test_health_warning_triggers(tmp_path: Path) -> None:
    rp = _write_fake_report(tmp_path, "2026-05-01 00:00:00 UTC")
    now_dt = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    # 5 losses totaling -1100 (-11% DD from 10k -> triggers LOSS_STREAK_WARNING & DRAWDOWN_WARNING)
    trades, eq = _make_trades([-220.0] * 5)

    h = health_monitor.evaluate_model_health(
        closed_trades=trades,
        recent_atrs=[48.4, 48.4],  # 2.2x of 22.0 baseline
        initial_equity=10_000.0,
        current_equity=eq,
        report_path=rp,
        now_utc=now_dt,
    )
    assert h["status"] == "WARNING"
    codes = {t["code"] for t in h["triggers"]}
    assert {
        "LOSS_STREAK_WARNING",
        "DRAWDOWN_WARNING",
        "ATR_DRIFT_WARNING",
        "MODEL_AGE_WARNING",
    }.issubset(codes)
    assert h["atr_ratio"] == 2.2
    assert h["model_age_days"] >= 180.0


def test_health_critical_rolling_and_streak(tmp_path: Path) -> None:
    rp = _write_fake_report(tmp_path, "2026-11-30 00:00:00 UTC")
    now_dt = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    # 25 trades: 6 wins of +50, then 19 losses including 6 consecutive trailing losses (-100 each)
    # Total net = +300 - 1900 = -1600 (-16% DD), PF = 300/1900 = 0.158, WR = 6/25 = 24%
    pnls = [50.0] * 6 + [-100.0] * 19
    trades, eq = _make_trades(pnls)

    h = health_monitor.evaluate_model_health(
        closed_trades=trades,
        recent_atrs=[21.0],
        initial_equity=10_000.0,
        current_equity=eq,
        report_path=rp,
        now_utc=now_dt,
    )
    assert h["status"] == "CRITICAL"
    assert h["rolling_ready"] is True
    codes = {t["code"] for t in h["triggers"]}
    assert {
        "LOSS_STREAK_CRITICAL",
        "DRAWDOWN_CRITICAL",
        "ROLLING_PF_CRITICAL",
        "ROLLING_WR_CRITICAL",
    }.issubset(codes)


def test_notify_health_alert_formats_and_handles_errors(monkeypatch) -> None:
    _set_smtp_cfg(monkeypatch)
    assert email_notifier.notify_health_alert({"status": "HEALTHY"}) == {
        "sent": False,
        "reason": "healthy",
    }

    fake_smtp = MagicMock()
    ctx_mgr = MagicMock()
    ctx_mgr.__enter__.return_value = fake_smtp
    ctx_mgr.__exit__.return_value = False
    monkeypatch.setattr(email_notifier.smtplib, "SMTP_SSL", lambda *a, **kw: ctx_mgr)

    critical_health = {
        "status": "CRITICAL",
        "status_label": "Kritis · Evaluasi Retrain",
        "evaluated_at_utc": "2026-12-02 12:00:00 UTC",
        "closed_trades_count": 25,
        "current_loss_streak": 6,
        "max_loss_streak": 6,
        "current_drawdown_pct": 16.0,
        "max_drawdown_pct": 16.0,
        "rolling_window": 25,
        "rolling_sample_count": 25,
        "rolling_ready": True,
        "rolling_pf": 0.45,
        "rolling_win_rate": 0.24,
        "atr_current_usd": 24.5,
        "atr_ratio": 1.11,
        "model_age_days": 30.0,
        "retrain_due_days": 180,
        "triggers": [
            {
                "code": "LOSS_STREAK_CRITICAL",
                "severity": "CRITICAL",
                "title": "Loss streak ekstrem (6x beruntun)",
                "detail": "Terjadi 6 kekalahan beruntun.",
            }
        ],
        "recommendation": "Evaluasi retrain model.",
    }
    res = email_notifier.notify_health_alert(critical_health)
    assert res["sent"] is True
    sent_msg = fake_smtp.send_message.call_args[0][0]
    assert "PERINGATAN KESEHATAN MODEL (CRITICAL)" in sent_msg["Subject"]

    def _boom(*args, **kwargs):
        raise OSError("smtp down")

    monkeypatch.setattr(email_notifier.smtplib, "SMTP_SSL", _boom)
    monkeypatch.setattr(email_notifier.smtplib, "SMTP", _boom)
    err = email_notifier.notify_health_alert(critical_health)
    assert err["sent"] is False
    assert "smtp down" in err["reason"]


def test_paper_trader_health_alert_deduplication(tmp_path: Path, monkeypatch) -> None:
    _set_smtp_cfg(monkeypatch)
    sent_subjects: list[str] = []
    monkeypatch.setattr(
        "src.paper_trader.notify_health_alert",
        lambda h: sent_subjects.append(h["alert_fingerprint"]) or {"sent": True},
    )

    db_path = tmp_path / "paper_health.db"
    trader = PaperTrader(db_path=db_path, initial_equity=10_000.0, notify=True)

    # Seed 5 losing closed trades -> WARNING
    with trader._connect() as conn:
        eq = 10_000.0
        for idx in range(1, 6):
            eq -= 100.0
            conn.execute(
                """
                INSERT INTO paper_trades (
                    signal_candle_utc, entry_time_utc, side, raw_entry_price, eff_entry_price,
                    sl_price, tp_price, atr_14, units_oz, lots, spread_usd, confidence,
                    horizon_bars, status, exit_time_utc, eff_exit_price, exit_reason,
                    pnl_usd, r_multiple, equity_after
                ) VALUES (?, ?, 'BUY', 3600, 3600.2, 3570, 3670, 20.0, 5.0, 0.05, 0.2, 0.52,
                          48, 'CLOSED', ?, 3570, 'SL', -100.0, -1.0, ?)
                """,
                (f"2026-12-01 0{idx}:00 UTC", f"2026-12-01 0{idx + 1}:00 UTC", f"2026-12-01 0{idx + 2}:00 UTC", eq),
            )

    h1, n1 = trader.record_and_maybe_notify_health(latest_atr_14=20.0)
    assert h1["status"] == "WARNING"
    assert n1 == {"sent": True}
    assert len(sent_subjects) == 1

    # Repeated check without new trade must deduplicate (no second email)
    h2, n2 = trader.record_and_maybe_notify_health(latest_atr_14=20.0)
    assert h2["status"] == "WARNING"
    assert n2 is None
    assert len(sent_subjects) == 1

    # 6th losing trade closes -> escalates to CRITICAL and sends new alert
    with trader._connect() as conn:
        conn.execute(
            """
            INSERT INTO paper_trades (
                signal_candle_utc, entry_time_utc, side, raw_entry_price, eff_entry_price,
                sl_price, tp_price, atr_14, units_oz, lots, spread_usd, confidence,
                horizon_bars, status, exit_time_utc, eff_exit_price, exit_reason,
                pnl_usd, r_multiple, equity_after
            ) VALUES ('2026-12-01 10:00 UTC', '2026-12-01 11:00 UTC', 'BUY', 3600, 3600.2, 3570, 3670, 20.0, 5.0, 0.05, 0.2, 0.52,
                      48, 'CLOSED', '2026-12-01 12:00 UTC', 3570, 'SL', -100.0, -1.0, 9400.0)
            """
        )

    h3, n3 = trader.record_and_maybe_notify_health(latest_atr_14=20.0)
    assert h3["status"] == "CRITICAL"
    assert n3 == {"sent": True}
    assert len(sent_subjects) == 2


def test_api_health_and_dashboard_elements(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "DASHBOARD_USER", "")
    monkeypatch.setattr(config, "DASHBOARD_PASSWORD", "")
    monkeypatch.setattr(config, "PAPER_DB_PATH", tmp_path / "api_health.db")

    client = TestClient(dashboard_app.app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "health-status-pill" in res_html.text
    assert "paper-health-panel" in res_html.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    h = res_health.json()
    assert h["status"] == "HEALTHY"
    assert "triggers" in h
    assert "thresholds" in h

    res_paper = client.get("/api/paper/status")
    assert res_paper.status_code == 200
    p = res_paper.json()
    assert "model_health" in p
    assert p["model_health"]["status"] == "HEALTHY"
