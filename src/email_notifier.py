"""Gmail SMTP App-Password email notifications for live XAUUSD AI signals and closed trades."""

from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any

import config

logger = logging.getLogger(__name__)


def is_email_configured() -> bool:
    """Return True when SMTP sender, App Password, and recipient email are all set."""
    return bool(
        config.SMTP_USER.strip()
        and config.SMTP_APP_PASSWORD.replace(" ", "").strip()
        and config.NOTIFY_EMAIL_TO.strip()
    )


def send_email(
    subject: str,
    body_text: str,
    body_html: str | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Send a plain-text + optional HTML email over Gmail SMTP SSL (or STARTTLS on port 587)."""
    if not is_email_configured():
        raise RuntimeError(
            "Email notification not configured (SMTP_USER, SMTP_APP_PASSWORD, NOTIFY_EMAIL_TO)."
        )

    sender = config.SMTP_USER.strip()
    password = config.SMTP_APP_PASSWORD.replace(" ", "").strip()
    recipient = config.NOTIFY_EMAIL_TO.strip()
    host = config.SMTP_HOST.strip() or "smtp.gmail.com"
    port = int(config.SMTP_PORT)

    msg = EmailMessage()
    msg["From"] = f"XAUUSD AI Terminal <{sender}>"
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body_text)
    if body_html:
        msg.add_alternative(body_html, subtype="html")

    ctx = ssl.create_default_context()
    ports_to_try = [port] if port in (465, 587) else [port]
    if port == 465:
        ports_to_try = [465, 587]

    last_exc: Exception | None = None
    for idx, p in enumerate(ports_to_try):
        try:
            if p == 587:
                with smtplib.SMTP(host, p, timeout=timeout) as smtp:
                    smtp.ehlo()
                    smtp.starttls(context=ctx)
                    smtp.ehlo()
                    smtp.login(sender, password)
                    smtp.send_message(msg)
            else:
                with smtplib.SMTP_SSL(host, p, context=ctx, timeout=timeout) as smtp:
                    smtp.login(sender, password)
                    smtp.send_message(msg)
            return {"sent": True, "to": recipient, "subject": subject, "port": p}
        except OSError as exc:
            last_exc = exc
            if idx < len(ports_to_try) - 1:
                continue
            raise

    assert last_exc is not None
    raise last_exc


def notify_signal(
    signal_result: dict[str, Any],
    log_outcome: dict[str, Any],
) -> dict[str, Any]:
    """Send email alert only when a newly logged closed-H1 candle emits BUY or SELL."""
    if not is_email_configured():
        return {"sent": False, "reason": "unconfigured"}
    if not log_outcome.get("newly_logged"):
        return {"sent": False, "reason": "duplicate_candle"}

    sig = str(signal_result.get("signal", "HOLD")).upper()
    if sig not in ("BUY", "SELL"):
        return {"sent": False, "reason": "hold_signal"}

    try:
        setup = signal_result.get("setup") or {}
        strat = signal_result.get("strategy_label") or f"Phase {signal_result.get('phase', 4)}"
        prob = signal_result.get("meta_win_prob")
        thr = float(signal_result.get("threshold", 0.50))
        prob_str = f"{float(prob):.3f}" if prob is not None else "—"
        drivers = signal_result.get("top_drivers") or []
        drivers_txt = "\n".join(
            f"  - {d['feature']} ({d['value']:.3f}): {d['shap_contrib']:+.4f}"
            for d in drivers[:3]
        )
        drivers_html = "".join(
            f"<li><code>{d['feature']}</code> ({d['value']:.3f}): <strong>{d['shap_contrib']:+.4f}</strong></li>"
            for d in drivers[:3]
        )

        ref_px = float(signal_result.get("reference_price", 0.0))
        candle_open = signal_result.get("candle_open_utc", "—")
        action_taken = log_outcome.get("action_taken", "—")
        dashboard_url = config.DASHBOARD_PUBLIC_URL
        sl_001 = float(setup.get("sl_distance_usd", 0.0))
        sl_cap = float(config.PHASE4_SNIPER_MAX_SL_USD_REF)
        sl_ok_str = (
            f"OK <= ${sl_cap:.0f}"
            if sl_001 <= sl_cap
            else f"TINGGI > ${sl_cap:.0f} (skip jika saldo < $200)"
        )

        subject = (
            f"[XAUUSD AI] {sig} @ ${ref_px:.2f} | P(win) {prob_str} ({candle_open})"
        )
        body_text = (
            f"SINYAL BARU XAUUSD H1: {sig}\n"
            f"Model         : {strat}\n"
            f"Candle UTC    : {candle_open}\n"
            f"Referensi     : ${ref_px:.2f} (ATR14: ${float(signal_result.get('atr_14', 0.0)):.2f})\n"
            f"Stop Loss     : ${setup.get('stop_loss', '—')} (-${sl_001:.2f})\n"
            f"Take Profit   : ${setup.get('take_profit', '—')} (+${float(setup.get('tp_distance_usd', 0.0)):.2f})\n"
            f"Lot & Risiko  : {float(setup.get('suggested_lots', 0.0)):.2f} lot ({float(setup.get('effective_risk_pct', 0.0)):.2f}% / ${float(setup.get('risk_usd', 0.0)):.2f})\n"
            f"Cek 0.01 ($100): SL -${sl_001:.2f} ({sl_ok_str})\n"
            f"Keyakinan AI  : P(win) = {prob_str} (ambang {thr:.2f})\n"
            f"Aksi Paper    : {action_taken}\n"
            f"Faktor SHAP:\n{drivers_txt or '  -'}\n\n"
            f"Dashboard: {dashboard_url}\n"
        )
        accent = "#0d7a5f" if sig == "BUY" else "#b42318"
        body_html = f"""
        <div style="font-family:Segoe UI,Arial,sans-serif;max-width:560px;background:#f7f9f8;color:#06525c;padding:24px;border:1px solid #d5e0dd;border-radius:6px;">
          <p style="margin:0 0 6px;font-size:12px;color:#4f7a81;">{strat} · {candle_open}</p>
          <h2 style="margin:0 0 14px;font-size:22px;color:{accent};">Sinyal {sig} · ${ref_px:.2f}</h2>
          <table style="width:100%;border-collapse:collapse;font-size:14px;background:#ffffff;border:1px solid #d5e0dd;">
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Stop Loss</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">${setup.get('stop_loss', '—')} (-${sl_001:.2f})</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Take Profit</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">${setup.get('take_profit', '—')} (+${float(setup.get('tp_distance_usd', 0.0)):.2f})</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Lot & Risiko</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">{float(setup.get('suggested_lots', 0.0)):.2f} lot ({float(setup.get('effective_risk_pct', 0.0)):.2f}% / ${float(setup.get('risk_usd', 0.0)):.2f})</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Cek 0.01 lot ($100)</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">SL -${sl_001:.2f} ({sl_ok_str})</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Keyakinan AI</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">P(win) {prob_str} vs {thr:.2f}</td></tr>
            <tr><td style="padding:8px 12px;">Paper Trader</td><td style="padding:8px 12px;font-family:monospace;">{action_taken}</td></tr>
          </table>
          <p style="margin:14px 0 6px;font-size:13px;font-weight:600;">Penggerak TreeSHAP teratas:</p>
          <ul style="margin:0 0 16px;padding-left:18px;font-size:13px;">{drivers_html or '<li>—</li>'}</ul>
          <a href="{dashboard_url}" style="display:inline-block;padding:10px 16px;background:#06525c;color:#f7f9f8;text-decoration:none;border-radius:4px;font-size:14px;">Buka Dashboard</a>
        </div>
        """
        return send_email(subject=subject, body_text=body_text, body_html=body_html)
    except Exception as exc:
        logger.warning("Failed sending signal notification email: %s", exc)
        return {"sent": False, "reason": str(exc)}


def notify_closed_trade(trade: dict[str, Any], current_equity: float) -> dict[str, Any]:
    """Send email alert when a paper trade closes (TP / SL / TIMEOUT / WEEKEND_CLOSE)."""
    if not is_email_configured():
        return {"sent": False, "reason": "unconfigured"}

    try:
        side = str(trade.get("side", "—"))
        reason = str(trade.get("exit_reason", "—"))
        pnl = float(trade.get("pnl_usd", 0.0))
        r_mult = float(trade.get("r_multiple", 0.0))
        entry_px = float(trade.get("eff_entry_price", 0.0))
        exit_px = float(trade.get("eff_exit_price", 0.0))
        exit_time = str(trade.get("exit_time_utc", "—"))
        dashboard_url = config.DASHBOARD_PUBLIC_URL

        sign = "+" if pnl >= 0 else ""
        subject = (
            f"[XAUUSD AI] Trade Ditutup ({reason}): {side} {sign}${pnl:.2f} ({r_mult:+.2f}R)"
        )
        body_text = (
            f"PAPER TRADE XAUUSD DITUTUP\n"
            f"Arah / Alasan : {side} ({reason})\n"
            f"Waktu Exit    : {exit_time}\n"
            f"Entry -> Exit : ${entry_px:.2f} -> ${exit_px:.2f}\n"
            f"PnL / R       : {sign}${pnl:.2f} ({r_mult:+.2f}R)\n"
            f"Equity Baru   : ${float(current_equity):.2f}\n\n"
            f"Dashboard: {dashboard_url}\n"
        )
        tone = "#0d7a5f" if pnl >= 0 else "#b42318"
        body_html = f"""
        <div style="font-family:Segoe UI,Arial,sans-serif;max-width:560px;background:#f7f9f8;color:#06525c;padding:24px;border:1px solid #d5e0dd;border-radius:6px;">
          <p style="margin:0 0 6px;font-size:12px;color:#4f7a81;">Paper Trader · {exit_time}</p>
          <h2 style="margin:0 0 14px;font-size:22px;color:{tone};">{side} Ditutup ({reason}) · {sign}${pnl:.2f}</h2>
          <table style="width:100%;border-collapse:collapse;font-size:14px;background:#ffffff;border:1px solid #d5e0dd;">
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Entry → Exit</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">${entry_px:.2f} → ${exit_px:.2f}</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Hasil R</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">{r_mult:+.2f}R</td></tr>
            <tr><td style="padding:8px 12px;">Equity Simulasi</td><td style="padding:8px 12px;font-family:monospace;">${float(current_equity):.2f}</td></tr>
          </table>
          <p style="margin:16px 0 0;"><a href="{dashboard_url}" style="display:inline-block;padding:10px 16px;background:#06525c;color:#f7f9f8;text-decoration:none;border-radius:4px;font-size:14px;">Lihat Riwayat di Dashboard</a></p>
        </div>
        """
        return send_email(subject=subject, body_text=body_text, body_html=body_html)
    except Exception as exc:
        logger.warning("Failed sending closed-trade notification email: %s", exc)
        return {"sent": False, "reason": str(exc)}


def notify_health_alert(health: dict[str, Any]) -> dict[str, Any]:
    """Send email warning when live model health status enters WARNING or CRITICAL."""
    if not is_email_configured():
        return {"sent": False, "reason": "unconfigured"}

    status = str(health.get("status", "HEALTHY")).upper()
    if status not in ("WARNING", "CRITICAL"):
        return {"sent": False, "reason": "healthy"}

    try:
        triggers = health.get("triggers") or []
        first_title = triggers[0]["title"] if triggers else str(health.get("status_label", status))
        dashboard_url = config.DASHBOARD_PUBLIC_URL

        rolling_pf_str = (
            f"{float(health.get('rolling_pf', 0.0)):.2f} "
            f"(WR {float(health.get('rolling_win_rate', 0.0)) * 100:.1f}%)"
            if health.get("rolling_ready")
            else f"Warm-up {health.get('rolling_sample_count', 0)}/{health.get('rolling_window', 25)} trade"
        )
        atr_cur = health.get("atr_current_usd")
        atr_ratio = health.get("atr_ratio")
        atr_str = (
            f"${float(atr_cur):.2f} ({float(atr_ratio):.2f}x baseline)"
            if atr_cur is not None and atr_ratio is not None
            else "—"
        )

        triggers_txt = "\n".join(
            f"  - [{t['severity']}] {t['title']}: {t['detail']}" for t in triggers
        )
        triggers_html = "".join(
            f"<li><strong>[{t['severity']}] {t['title']}</strong>: {t['detail']}</li>"
            for t in triggers
        )

        subject = f"[XAUUSD AI] PERINGATAN KESEHATAN MODEL ({status}): {first_title}"
        body_text = (
            f"MONITOR KESEHATAN MODEL XAUUSD H1: {status} ({health.get('status_label', status)})\n"
            f"Evaluasi UTC  : {health.get('evaluated_at_utc', '—')}\n"
            f"Trade Tertutup: {health.get('closed_trades_count', 0)}\n"
            f"Loss Streak   : {health.get('current_loss_streak', 0)}x (maks {health.get('max_loss_streak', 0)}x)\n"
            f"Drawdown Aktif: {float(health.get('current_drawdown_pct', 0.0)):.2f}% (maks {float(health.get('max_drawdown_pct', 0.0)):.2f}%)\n"
            f"Rolling Perf  : {rolling_pf_str}\n"
            f"ATR Drift     : {atr_str}\n"
            f"Umur Model    : {float(health.get('model_age_days', 0.0)):.1f} hari (jadwal {health.get('retrain_due_days', 180)} hari)\n\n"
            f"Pemicu Peringatan:\n{triggers_txt or '  -'}\n\n"
            f"Rekomendasi: {health.get('recommendation', '—')}\n"
            f"Dashboard  : {dashboard_url}\n"
        )

        tone = "#b42318" if status == "CRITICAL" else "#9a6b1e"
        body_html = f"""
        <div style="font-family:Segoe UI,Arial,sans-serif;max-width:580px;background:#f7f9f8;color:#06525c;padding:24px;border:1px solid #d5e0dd;border-radius:6px;">
          <p style="margin:0 0 6px;font-size:12px;color:#4f7a81;">Model Health Monitor · {health.get('evaluated_at_utc', '—')}</p>
          <h2 style="margin:0 0 12px;font-size:21px;color:{tone};">Peringatan Kesehatan Model: {status}</h2>
          <p style="margin:0 0 14px;font-size:14px;line-height:1.5;">{health.get('recommendation', '')}</p>
          <table style="width:100%;border-collapse:collapse;font-size:14px;background:#ffffff;border:1px solid #d5e0dd;margin-bottom:14px;">
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Loss Streak Aktif</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">{health.get('current_loss_streak', 0)}x (maks {health.get('max_loss_streak', 0)}x)</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Drawdown Aktif</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">{float(health.get('current_drawdown_pct', 0.0)):.2f}% (maks {float(health.get('max_drawdown_pct', 0.0)):.2f}%)</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">Rolling {health.get('rolling_window', 25)}-Trade</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">{rolling_pf_str}</td></tr>
            <tr><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;">ATR Drift</td><td style="padding:8px 12px;border-bottom:1px solid #eef3f1;font-family:monospace;">{atr_str}</td></tr>
            <tr><td style="padding:8px 12px;">Umur Model</td><td style="padding:8px 12px;font-family:monospace;">{float(health.get('model_age_days', 0.0)):.1f} / {health.get('retrain_due_days', 180)} hari</td></tr>
          </table>
          <p style="margin:0 0 6px;font-size:13px;font-weight:600;">Pemicu Terdeteksi:</p>
          <ul style="margin:0 0 16px;padding-left:18px;font-size:13px;">{triggers_html or '<li>—</li>'}</ul>
          <a href="{dashboard_url}#paper" style="display:inline-block;padding:10px 16px;background:#06525c;color:#f7f9f8;text-decoration:none;border-radius:4px;font-size:14px;">Cek Dashboard</a>
        </div>
        """
        return send_email(subject=subject, body_text=body_text, body_html=body_html)
    except Exception as exc:
        logger.warning("Failed sending health alert email: %s", exc)
        return {"sent": False, "reason": str(exc)}


def send_test_email() -> dict[str, Any]:
    """Send a connectivity verification email via Gmail SMTP."""
    dashboard_url = config.DASHBOARD_PUBLIC_URL
    subject = "[XAUUSD AI] Notifikasi Gmail Aktif (Phase 4)"
    body_text = (
        "Notifikasi Gmail SMTP untuk XAUUSD AI Terminal (Phase 4 R-Weighted) aktif.\n"
        f"Pengirim : {config.SMTP_USER}\n"
        f"Penerima : {config.NOTIFY_EMAIL_TO}\n"
        f"Dashboard: {dashboard_url}\n\n"
        "Anda akan menerima email otomatis setiap kali sinyal BUY/SELL baru muncul atau posisi paper trade ditutup.\n"
    )
    body_html = f"""
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:560px;background:#f7f9f8;color:#06525c;padding:24px;border:1px solid #d5e0dd;border-radius:6px;">
      <p style="margin:0 0 6px;font-size:12px;color:#4f7a81;">XAUUSD AI Terminal · Phase 4 R-Weighted</p>
      <h2 style="margin:0 0 12px;font-size:20px;">Notifikasi Gmail Aktif</h2>
      <p style="margin:0 0 14px;font-size:14px;line-height:1.5;">
        Koneksi SMTP Gmail berhasil diverifikasi. Setiap sinyal baru <strong>BUY / SELL</strong> atau penutupan trade pada Paper Trader VPS akan langsung dikirim ke <strong>{config.NOTIFY_EMAIL_TO}</strong>.
      </p>
      <a href="{dashboard_url}" style="display:inline-block;padding:10px 16px;background:#06525c;color:#f7f9f8;text-decoration:none;border-radius:4px;font-size:14px;">Buka Dashboard</a>
    </div>
    """
    return send_email(subject=subject, body_text=body_text, body_html=body_html)
