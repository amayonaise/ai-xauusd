"""Live Model Health Monitor & Concept/Volatility Drift Detector (Lapis 1)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config

TRADE_DRIVEN_PREFIXES = ("LOSS_STREAK_", "DRAWDOWN_", "ROLLING_")


def _parse_model_age_days(
    report_path: Path,
    now_utc: datetime,
) -> tuple[float, str | None]:
    """Return (age_in_days, trained_at_utc_str) from walk-forward report JSON or mtime."""
    trained_dt: datetime | None = None
    trained_str: str | None = None

    if report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            raw_ts = str(rep.get("generated_at_utc") or "").strip()
            if raw_ts:
                cleaned = raw_ts.replace(" UTC", "").strip()
                trained_dt = datetime.strptime(cleaned, "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=timezone.utc
                )
                trained_str = raw_ts
        except Exception:
            trained_dt = None

        if trained_dt is None:
            trained_dt = datetime.fromtimestamp(report_path.stat().st_mtime, tz=timezone.utc)
            trained_str = trained_dt.strftime("%Y-%m-%d %H:%M:%S UTC")

    if trained_dt is None:
        return 0.0, None

    age_days = max(0.0, (now_utc - trained_dt).total_seconds() / 86400.0)
    return round(age_days, 1), trained_str


def _build_fingerprint(
    status: str,
    triggers: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    now_utc: datetime,
) -> str:
    """Create a deterministic alert fingerprint preventing duplicate emails."""
    if status == "HEALTHY" or not triggers:
        return ""

    codes = sorted(t["code"] for t in triggers)
    has_trade_trigger = any(c.startswith(TRADE_DRIVEN_PREFIXES) for c in codes)
    if has_trade_trigger:
        last_id = (
            closed_trades[-1].get("id")
            if closed_trades and closed_trades[-1].get("id") is not None
            else len(closed_trades)
        )
        scope = f"trade:{last_id}"
    elif "ATR_DRIFT_WARNING" in codes:
        scope = f"day:{now_utc.strftime('%Y-%m-%d')}"
    else:
        iso_y, iso_w, _ = now_utc.isocalendar()
        scope = f"week:{iso_y}-W{iso_w:02d}"

    return f"{status}|{','.join(codes)}|{scope}"


def evaluate_model_health(
    closed_trades: list[dict[str, Any]],
    recent_atrs: list[float],
    initial_equity: float,
    current_equity: float,
    report_path: Path = config.PHASE4_REPORT_PATH,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Evaluate live model health, drift signals, and deterministic alert fingerprint."""
    now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    init_eq = float(initial_equity)
    cur_eq = float(current_equity)
    n_closed = len(closed_trades)

    # Loss streaks & peak-to-trough drawdown across closed equity series
    pnls = [float(t.get("pnl_usd") or 0.0) for t in closed_trades]
    cur_loss_streak = 0
    for pnl in reversed(pnls):
        if pnl < 0.0:
            cur_loss_streak += 1
        else:
            break

    max_loss_streak = 0
    run_ls = 0
    for pnl in pnls:
        if pnl < 0.0:
            run_ls += 1
            if run_ls > max_loss_streak:
                max_loss_streak = run_ls
        else:
            run_ls = 0

    eq_curve = [init_eq] + [float(t.get("equity_after") or init_eq) for t in closed_trades]
    peak = init_eq
    max_dd_pct = 0.0
    for eq in eq_curve:
        if eq > peak:
            peak = eq
        if peak > 0.0:
            dd = max(0.0, (peak - eq) / peak * 100.0)
            if dd > max_dd_pct:
                max_dd_pct = dd
    current_dd_pct = max(0.0, (peak - cur_eq) / peak * 100.0) if peak > 0.0 else 0.0

    # Rolling performance window
    rolling_window = int(config.HEALTH_ROLLING_WINDOW_TRADES)
    rolling_slice = pnls[-rolling_window:] if n_closed > 0 else []
    rolling_sample_count = len(rolling_slice)
    rolling_ready = n_closed >= rolling_window

    if rolling_slice:
        gp = sum(p for p in rolling_slice if p > 0.0)
        gl = abs(sum(p for p in rolling_slice if p < 0.0))
        rolling_pf = gp / gl if gl > 0.0 else (99.0 if gp > 0.0 else 0.0)
        rolling_wr = sum(1 for p in rolling_slice if p > 0.0) / rolling_sample_count
        rolling_net_pnl = sum(rolling_slice)
    else:
        rolling_pf = 0.0
        rolling_wr = 0.0
        rolling_net_pnl = 0.0

    # Volatility / ATR drift
    valid_atrs = [float(a) for a in recent_atrs if a is not None and math.isfinite(float(a)) and float(a) > 0.0]
    atr_current = (sum(valid_atrs) / len(valid_atrs)) if valid_atrs else None
    atr_baseline = float(config.HEALTH_BASELINE_ATR_USD)
    atr_ratio = (atr_current / atr_baseline) if (atr_current is not None and atr_baseline > 0.0) else None

    # Model age
    model_age_days, model_trained_at = _parse_model_age_days(Path(report_path), now_dt)

    # Trigger evaluation
    triggers: list[dict[str, str]] = []

    if cur_loss_streak >= config.HEALTH_CRITICAL_LOSS_STREAK:
        triggers.append(
            {
                "code": "LOSS_STREAK_CRITICAL",
                "severity": "CRITICAL",
                "title": f"Loss streak ekstrem ({cur_loss_streak}x beruntun)",
                "detail": (
                    f"Terjadi {cur_loss_streak} kekalahan beruntun "
                    f"(>= batas kritis {config.HEALTH_CRITICAL_LOSS_STREAK}x; rekor historis 5x)."
                ),
            }
        )
    elif cur_loss_streak >= config.HEALTH_WARN_LOSS_STREAK:
        triggers.append(
            {
                "code": "LOSS_STREAK_WARNING",
                "severity": "WARNING",
                "title": f"Loss streak tinggi ({cur_loss_streak}x beruntun)",
                "detail": (
                    f"Sudah {cur_loss_streak}x SL beruntun (ambang pantau {config.HEALTH_WARN_LOSS_STREAK}x)."
                ),
            }
        )

    if current_dd_pct >= config.HEALTH_CRITICAL_DRAWDOWN_PCT:
        triggers.append(
            {
                "code": "DRAWDOWN_CRITICAL",
                "severity": "CRITICAL",
                "title": f"Drawdown kritis ({current_dd_pct:.2f}%)",
                "detail": (
                    f"Drawdown aktif {current_dd_pct:.2f}% melewati batas kritis "
                    f"{config.HEALTH_CRITICAL_DRAWDOWN_PCT:.1f}%."
                ),
            }
        )
    elif current_dd_pct >= config.HEALTH_WARN_DRAWDOWN_PCT:
        triggers.append(
            {
                "code": "DRAWDOWN_WARNING",
                "severity": "WARNING",
                "title": f"Drawdown meningkat ({current_dd_pct:.2f}%)",
                "detail": (
                    f"Drawdown aktif {current_dd_pct:.2f}% melewati ambang waspada "
                    f"{config.HEALTH_WARN_DRAWDOWN_PCT:.1f}%."
                ),
            }
        )

    if rolling_ready and rolling_pf < config.HEALTH_MIN_ROLLING_PF:
        triggers.append(
            {
                "code": "ROLLING_PF_CRITICAL",
                "severity": "CRITICAL",
                "title": f"Rolling PF jatuh ({rolling_pf:.2f})",
                "detail": (
                    f"Profit Factor {rolling_window} trade terakhir {rolling_pf:.2f} "
                    f"(< batas minimum {config.HEALTH_MIN_ROLLING_PF:.2f})."
                ),
            }
        )

    if rolling_ready and rolling_wr < config.HEALTH_MIN_ROLLING_WR:
        triggers.append(
            {
                "code": "ROLLING_WR_CRITICAL",
                "severity": "CRITICAL",
                "title": f"Rolling Win Rate rendah ({rolling_wr * 100:.1f}%)",
                "detail": (
                    f"Win Rate {rolling_window} trade terakhir {rolling_wr * 100:.1f}% "
                    f"(< batas minimum {config.HEALTH_MIN_ROLLING_WR * 100:.0f}%)."
                ),
            }
        )

    if atr_ratio is not None and atr_ratio >= config.HEALTH_ATR_DRIFT_WARN_MULT:
        triggers.append(
            {
                "code": "ATR_DRIFT_WARNING",
                "severity": "WARNING",
                "title": f"Volatilitas ekstrem ({atr_ratio:.2f}x baseline)",
                "detail": (
                    f"Rata-rata ATR14 (${atr_current:.2f}) melampaui "
                    f"{config.HEALTH_ATR_DRIFT_WARN_MULT:.1f}x baseline (${atr_baseline:.2f})."
                ),
            }
        )

    if model_age_days >= config.HEALTH_MODEL_RETRAIN_DAYS:
        triggers.append(
            {
                "code": "MODEL_AGE_WARNING",
                "severity": "WARNING",
                "title": f"Jadwal retrain 6 bulan ({model_age_days:.0f} hari)",
                "detail": (
                    f"Umur model sudah {model_age_days:.0f} hari "
                    f"(>= jadwal retrain {config.HEALTH_MODEL_RETRAIN_DAYS} hari)."
                ),
            }
        )

    if any(t["severity"] == "CRITICAL" for t in triggers):
        status = "CRITICAL"
        status_label = "Kritis · Evaluasi Retrain"
        recommendation = (
            "Pertimbangkan jeda entry manual dan jalankan evaluasi retrain walk-forward di PC lokal (MT5)."
        )
    elif triggers:
        status = "WARNING"
        status_label = "Perlu Perhatian"
        recommendation = (
            "Pantau kualitas sinyal; pastikan ukuran risiko atau SL sesuai batas aman modal Anda."
        )
    else:
        status = "HEALTHY"
        status_label = "Model Sehat"
        recommendation = "Semua metrik performa dan volatilitas berada dalam batas wajar."

    fingerprint = _build_fingerprint(status, triggers, closed_trades, now_dt)

    return {
        "status": status,
        "status_label": status_label,
        "evaluated_at_utc": now_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "closed_trades_count": n_closed,
        "current_loss_streak": cur_loss_streak,
        "max_loss_streak": max_loss_streak,
        "current_drawdown_pct": round(current_dd_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "rolling_window": rolling_window,
        "rolling_sample_count": rolling_sample_count,
        "rolling_ready": rolling_ready,
        "rolling_pf": round(rolling_pf, 3),
        "rolling_win_rate": round(rolling_wr, 4),
        "rolling_net_pnl_usd": round(rolling_net_pnl, 2),
        "atr_current_usd": round(atr_current, 2) if atr_current is not None else None,
        "atr_baseline_usd": round(atr_baseline, 2),
        "atr_ratio": round(atr_ratio, 2) if atr_ratio is not None else None,
        "model_age_days": model_age_days,
        "model_trained_at_utc": model_trained_at,
        "retrain_due_days": int(config.HEALTH_MODEL_RETRAIN_DAYS),
        "triggers": triggers,
        "recommendation": recommendation,
        "alert_fingerprint": fingerprint,
        "thresholds": {
            "warn_loss_streak": config.HEALTH_WARN_LOSS_STREAK,
            "critical_loss_streak": config.HEALTH_CRITICAL_LOSS_STREAK,
            "min_rolling_pf": config.HEALTH_MIN_ROLLING_PF,
            "min_rolling_wr": config.HEALTH_MIN_ROLLING_WR,
            "warn_drawdown_pct": config.HEALTH_WARN_DRAWDOWN_PCT,
            "critical_drawdown_pct": config.HEALTH_CRITICAL_DRAWDOWN_PCT,
            "atr_drift_warn_mult": config.HEALTH_ATR_DRIFT_WARN_MULT,
            "retrain_due_days": config.HEALTH_MODEL_RETRAIN_DAYS,
        },
    }
