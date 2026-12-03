"""FastAPI backend serving live XAUUSD Phase 3.5 AI signals, backtest OOS, and paper trading."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import os
import secrets
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import fetch_latest_bundle
from src.email_notifier import is_email_configured, send_test_email
from src.live_price_stream import live_hub
from src.paper_trader import PaperTrader
from src.signal_engine import generate_latest_signal
from src.twelvedata_client import load_forming_bar

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI) -> Any:
    if os.getenv("DISABLE_LIVE_STREAM") != "1":
        if config.DATA_PROVIDER == "twelvedata":
            live_hub.seed_forming_candle(load_forming_bar())
        await live_hub.start()
    try:
        yield
    finally:
        await live_hub.stop()


app = FastAPI(title="XAUUSD AI Quant Terminal", version="3.5", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_feed_lock = threading.Lock()

BACKTEST_SPECS: dict[str, dict[str, Any]] = {
    "phase4_sniper": {
        "label": "Phase 4.2 · Bag10+Temp Sniper (0.52 · Non-Asia · SELL D1↓)",
        "baseline_label": "Unfiltered EMA+ADX",
        "report_path": config.PHASE42_REPORT_PATH,
        "trades_path": config.PHASE42_TRADES_PATH,
        "scaled_key": "selected_sniper_scaled",
        "fixed_key": "selected_sniper_fixed",
        "baseline_key": "unfiltered_ema_adx",
    },
    "phase4": {
        "label": "Phase 4 R-Weighted Trend (thr=0.50)",
        "baseline_label": "Unfiltered EMA+ADX",
        "report_path": config.PHASE4_REPORT_PATH,
        "trades_path": config.PHASE4_TRADES_PATH,
        "scaled_key": "selected_pure_lgbm_scaled_same_thr",
        "fixed_key": "selected_pure_lgbm_fixed",
        "baseline_key": "unfiltered_ema_adx",
    },
    "phase35": {
        "label": "Phase 3.5 Trend (ADX > 20)",
        "baseline_label": "Unfiltered EMA+ADX",
        "report_path": config.PHASE35_REPORT_PATH,
        "trades_path": config.PHASE35_TRADES_PATH,
        "scaled_key": "selected_pure_lgbm_scaled_same_thr",
        "fixed_key": "selected_pure_lgbm_fixed",
        "baseline_key": "unfiltered_ema_adx",
    },
    "pullback": {
        "label": "Trend-Pullback H1 (D1+H4 Dip)",
        "baseline_label": "Unfiltered Pullback H1",
        "report_path": config.PB_REPORT_PATH,
        "trades_path": config.PB_TRADES_PATH,
        "scaled_key": "selected_pb_lgbm_scaled_same_thr",
        "fixed_key": "selected_pb_lgbm_fixed",
        "baseline_key": "unfiltered_trend_pullback",
    },
}


def _recompute_filtered_backtest(
    tdf: pd.DataFrame,
    min_conf: float,
    min_entry_hour: int,
    initial_equity: float = config.INITIAL_EQUITY,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Filter OOS trades by confidence + Non-Asia UTC hour and recompute proportional summaries."""
    out = tdf.copy()
    out["entry_dt"] = pd.to_datetime(out["entry_time"], utc=True)
    out["exit_dt"] = pd.to_datetime(out["exit_time"], utc=True)
    mask = (out["confidence"].astype(float) >= float(min_conf)) & (
        out["entry_dt"].dt.hour >= int(min_entry_hour)
    )
    out = out.loc[mask].sort_values("exit_dt").reset_index(drop=True)

    def _simulate_mode(fixed_risk_pct: float | None) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
        eq = float(initial_equity)
        peak = eq
        max_dd = 0.0
        pnls: list[float] = []
        eqs: list[float] = []
        r_mults = out["r_multiple"].astype(float).tolist()
        risk_pcts = out["risk_pct_used"].astype(float).tolist()

        for r_val, rp_val in zip(r_mults, risk_pcts):
            rp = fixed_risk_pct if fixed_risk_pct is not None else rp_val
            pnl = eq * (rp / 100.0) * r_val
            eq = max(0.0, eq + pnl)
            peak = max(peak, eq)
            if peak > 0.0:
                max_dd = max(max_dd, (peak - eq) / peak * 100.0)
            pnls.append(pnl)
            eqs.append(eq)

        pnl_arr = np.asarray(pnls, dtype=float)
        if len(pnl_arr) == 0:
            summary = {
                "threshold": round(float(min_conf), 3),
                "total_trades": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "expectancy_usd": 0.0,
                "expectancy_r": 0.0,
                "total_return_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "sharpe_daily": 0.0,
                "total_swap_usd": 0.0,
                "final_equity": round(float(initial_equity), 2),
                "yearly_summary": [],
            }
            return pd.Series([], dtype=float), pd.Series([], dtype=float), summary

        wins = pnl_arr[pnl_arr > 0.0]
        losses = pnl_arr[pnl_arr < 0.0]
        gp = float(wins.sum()) if len(wins) else 0.0
        gl = float(np.abs(losses.sum())) if len(losses) else 0.0
        pf = gp / gl if gl > 0.0 else (99.0 if gp > 0.0 else 0.0)

        eq_series = pd.Series([float(initial_equity)] + eqs, index=[out["exit_dt"].iloc[0] - pd.Timedelta(hours=1)] + out["exit_dt"].tolist())
        daily_ret = eq_series.resample("1D").last().ffill().pct_change().dropna()
        sharpe = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252.0)) if len(daily_ret) > 2 and daily_ret.std() > 1e-12 else 0.0

        tmp = out.copy()
        tmp["sim_pnl"] = pnl_arr
        tmp["year"] = tmp["exit_dt"].dt.year
        yearly: list[dict[str, Any]] = []
        for yr, grp in tmp.groupby("year"):
            yp = grp["sim_pnl"].to_numpy(dtype=float)
            ygp = float(yp[yp > 0.0].sum())
            ygl = float(np.abs(yp[yp < 0.0].sum()))
            yearly.append(
                {
                    "year": int(yr),
                    "trades": int(len(grp)),
                    "win_rate": round(float((yp > 0.0).mean()), 4),
                    "profit_factor": round(ygp / ygl if ygl > 0.0 else (99.0 if ygp > 0.0 else 0.0), 3),
                    "net_pnl_usd": round(float(yp.sum()), 2),
                }
            )

        summary = {
            "threshold": round(float(min_conf), 3),
            "total_trades": int(len(out)),
            "buy_trades": int((out["side"] == "BUY").sum()),
            "sell_trades": int((out["side"] == "SELL").sum()),
            "win_rate": round(float((pnl_arr > 0.0).mean()), 4),
            "profit_factor": round(float(pf), 3),
            "expectancy_usd": round(float(pnl_arr.mean()), 2),
            "expectancy_r": round(float(out["r_multiple"].mean()), 4),
            "total_return_pct": round(((eq / float(initial_equity)) - 1.0) * 100.0, 2),
            "max_drawdown_pct": round(float(max_dd), 2),
            "sharpe_daily": round(sharpe, 3),
            "total_swap_usd": round(float(out["swap_usd"].sum()), 2),
            "final_equity": round(float(eq), 2),
            "yearly_summary": yearly,
        }
        return pd.Series(pnl_arr), pd.Series(eqs), summary

    s_pnls, s_eqs, scaled_summary = _simulate_mode(fixed_risk_pct=None)
    _, _, fixed_summary = _simulate_mode(fixed_risk_pct=1.0)
    if not out.empty:
        out["pnl_usd"] = s_pnls.to_numpy()
        out["equity_after"] = s_eqs.to_numpy()
    return out, scaled_summary, fixed_summary


def _build_all_models_comparison() -> list[dict[str, Any]]:
    rows_spec = [
        (
            "phase4",
            config.PHASE4_REPORT_PATH,
            "selected_pure_lgbm_scaled_same_thr",
            "Phase 4 R-Weighted",
            "ADX > 20 · EMA20/50 · Bobot |R|",
            "Baseline (thr 0.50)",
        ),
        (
            "phase35",
            config.PHASE35_REPORT_PATH,
            "selected_pure_lgbm_scaled_same_thr",
            "Phase 3.5 Trend",
            "ADX > 20 · EMA20/50 MTF",
            "Tersedia (Switcher)",
        ),
        (
            "pullback",
            config.PB_REPORT_PATH,
            "selected_pb_lgbm_scaled_same_thr",
            "Trend-Pullback H1",
            "D1+H4 Searah · Dip EMA20",
            "Tersedia (Switcher)",
        ),
        (
            "session_breakout",
            config.SB_REPORT_PATH,
            "selected_sb_lgbm_scaled_same_thr",
            "Session Breakout H1",
            "Range Asia · Break London/NY",
            "Riset Saja (Negatif)",
        ),
        (
            "mean_reversion",
            config.MR_REPORT_PATH,
            "selected_mr_lgbm_scaled_same_thr",
            "Mean-Reversion H1",
            "ADX <= 20 · Sideways BB/RSI",
            "Riset Saja (Negatif)",
        ),
    ]
    out: list[dict[str, Any]] = []
    if config.PHASE42_REPORT_PATH.exists():
        p42_rep = json.loads(config.PHASE42_REPORT_PATH.read_text(encoding="utf-8"))
        sniper_scaled = p42_rep.get("selected_sniper_scaled") or {}
        out.append(
            {
                "key": "phase4_sniper",
                "name": "Phase 4.2 · Bag10+Temp Sniper",
                "regime": "10-Seed + Temp · >=0.52 · Non-Asia · SELL D1↓",
                "threshold": sniper_scaled.get("threshold"),
                "total_trades": sniper_scaled.get("total_trades"),
                "win_rate": sniper_scaled.get("win_rate"),
                "profit_factor": sniper_scaled.get("profit_factor"),
                "total_return_pct": sniper_scaled.get("total_return_pct"),
                "max_drawdown_pct": sniper_scaled.get("max_drawdown_pct"),
                "sharpe_daily": sniper_scaled.get("sharpe_daily"),
                "status": "Aktif (Paper, Alert & MT5)",
            }
        )
    elif config.PHASE4_TRADES_PATH.exists():
        raw_p4 = pd.read_csv(config.PHASE4_TRADES_PATH)
        _, sniper_scaled, _ = _recompute_filtered_backtest(
            raw_p4,
            min_conf=config.PHASE4_SNIPER_THRESHOLD,
            min_entry_hour=config.PHASE4_SNIPER_NON_ASIA_START_UTC,
        )
        out.append(
            {
                "key": "phase4_sniper",
                "name": "Phase 4 · Opsi 1 (Sniper)",
                "regime": "P(win) >= 0.52 · Non-Asia 07–23 UTC",
                "threshold": sniper_scaled.get("threshold"),
                "total_trades": sniper_scaled.get("total_trades"),
                "win_rate": sniper_scaled.get("win_rate"),
                "profit_factor": sniper_scaled.get("profit_factor"),
                "total_return_pct": sniper_scaled.get("total_return_pct"),
                "max_drawdown_pct": sniper_scaled.get("max_drawdown_pct"),
                "sharpe_daily": sniper_scaled.get("sharpe_daily"),
                "status": "Aktif (Paper & Alert)",
            }
        )
    for key, path, summary_key, name, regime, status in rows_spec:
        if not path.exists():
            continue
        rep = json.loads(path.read_text(encoding="utf-8"))
        m = rep.get(summary_key) or {}
        out.append(
            {
                "key": key,
                "name": name,
                "regime": regime,
                "threshold": m.get("threshold"),
                "total_trades": m.get("total_trades"),
                "win_rate": m.get("win_rate"),
                "profit_factor": m.get("profit_factor"),
                "total_return_pct": m.get("total_return_pct"),
                "max_drawdown_pct": m.get("max_drawdown_pct"),
                "sharpe_daily": m.get("sharpe_daily"),
                "status": status,
            }
        )
    return out


@app.middleware("http")
async def basic_auth_middleware(request: Request, call_next: Any) -> Any:
    """Enforce HTTP Basic Auth when DASHBOARD_USER and DASHBOARD_PASSWORD are configured."""
    user = config.DASHBOARD_USER
    pwd = config.DASHBOARD_PASSWORD
    if user and pwd:
        auth_header = request.headers.get("Authorization", "")
        authorized = False
        if auth_header.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
                req_user, req_pwd = decoded.split(":", 1)
                authorized = secrets.compare_digest(req_user, user) and secrets.compare_digest(
                    req_pwd, pwd
                )
            except Exception:
                authorized = False
        if not authorized:
            return Response(
                content="Authentication required",
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="XAUUSD AI Terminal"'},
            )
    return await call_next(request)


class PaperStepRequest(BaseModel):
    balance: float = config.INITIAL_EQUITY
    risk: float = config.RISK_PER_TRADE * 100.0
    ignore_news: bool = False


def _to_unix_sec(ts: Any) -> int:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return int(t.timestamp())


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not np.isfinite(f) else round(f, 4)


def _format_candles(xau_h1: pd.DataFrame, limit: int = 160) -> list[dict[str, Any]]:
    df = xau_h1.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
    close = df["close"].astype(float)
    df["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    df["ema50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()

    tail = df.tail(limit)
    records: list[dict[str, Any]] = []
    seen_times: set[int] = set()
    for _, row in tail.iterrows():
        t_sec = _to_unix_sec(row["time"])
        if t_sec in seen_times:
            continue
        seen_times.add(t_sec)
        records.append(
            {
                "time": t_sec,
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
                "ema20": _safe_float(row["ema20"]),
                "ema50": _safe_float(row["ema50"]),
            }
        )
    return records


def _get_closed_paper_trades(limit: int = 30) -> list[dict[str, Any]]:
    db_path = config.PAPER_DB_PATH
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM paper_trades WHERE status = 'CLOSED' ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(
        path=str(STATIC_DIR / "index.html"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/overview")
def api_overview(
    balance: float = Query(default=config.INITIAL_EQUITY, gt=0.0),
    risk: float = Query(default=config.RISK_PER_TRADE * 100.0, gt=0.0, le=10.0),
    fixed_risk: bool = Query(default=False),
    ignore_news: bool = Query(default=False),
    strategy: str = Query(default=config.DEFAULT_LIVE_STRATEGY),
) -> dict[str, Any]:
    if strategy not in BACKTEST_SPECS:
        raise HTTPException(status_code=400, detail=f"Unsupported strategy: {strategy}")

    paper_status = PaperTrader().get_status()
    try:
        with _feed_lock:
            bundle = fetch_latest_bundle(
                h1_bars=600,
                h4_bars=300,
                d1_bars=150,
                drop_unclosed=True,
            )
            sig = generate_latest_signal(
                balance=balance,
                risk_pct=risk,
                ignore_news=ignore_news,
                use_prob_sizing=not fixed_risk,
                market_bundle=bundle,
                strategy=strategy,
            )
        if config.DATA_PROVIDER == "twelvedata":
            live_hub.seed_forming_candle(load_forming_bar())
        candles = _format_candles(bundle[0], limit=160)
        return {
            "mt5_connected": True,
            "data_provider": config.DATA_PROVIDER,
            "strategy": strategy,
            "error": None,
            "signal": sig,
            "candles": candles,
            "paper_status": paper_status,
            "live_quote": live_hub.snapshot(),
        }
    except Exception as exc:
        return {
            "mt5_connected": False,
            "data_provider": config.DATA_PROVIDER,
            "strategy": strategy,
            "error": str(exc),
            "signal": None,
            "candles": [],
            "paper_status": paper_status,
            "live_quote": live_hub.snapshot(),
        }


@app.get("/api/stream")
async def api_stream(request: Request) -> StreamingResponse:
    """Server-Sent Events stream pushing sub-second live XAU/USD quotes and forming H1 bar."""

    async def event_generator() -> Any:
        try:
            async for event in live_hub.subscribe(keepalive_sec=15.0):
                if await request.is_disconnected():
                    break
                if event is None:
                    yield ": keepalive\n\n"
                else:
                    yield f"data: {json.dumps(event)}\n\n"
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/backtest")
def api_backtest(strategy: str = Query(default=config.DEFAULT_LIVE_STRATEGY)) -> dict[str, Any]:
    if strategy not in BACKTEST_SPECS:
        raise HTTPException(status_code=400, detail=f"Unsupported strategy: {strategy}")

    spec = BACKTEST_SPECS[strategy]
    report_path = spec["report_path"]
    trades_path = spec["trades_path"]
    if not report_path.exists():
        raise HTTPException(status_code=404, detail=f"Report not found: {report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))

    equity_curve: list[dict[str, Any]] = []
    all_trades: list[dict[str, Any]] = []
    recent_trades: list[dict[str, Any]] = []
    scaled_summary = report.get(spec["scaled_key"])
    fixed_summary = report.get(spec["fixed_key"])

    if trades_path.exists():
        tdf = pd.read_csv(trades_path)
        if not tdf.empty:
            if spec.get("filter_min_conf") is not None or spec.get("filter_min_entry_hour") is not None:
                tdf, scaled_summary, fixed_summary = _recompute_filtered_backtest(
                    tdf,
                    min_conf=float(spec.get("filter_min_conf", 0.0)),
                    min_entry_hour=int(spec.get("filter_min_entry_hour", 0)),
                )
            else:
                tdf["entry_dt"] = pd.to_datetime(tdf["entry_time"], utc=True)
                tdf["exit_dt"] = pd.to_datetime(tdf["exit_time"], utc=True)
                tdf = tdf.sort_values("exit_dt").reset_index(drop=True)

        if not tdf.empty:
            first_time = _to_unix_sec(tdf["exit_dt"].iloc[0] - pd.Timedelta(hours=1))
            eq_by_time: dict[int, dict[str, Any]] = {
                first_time: {
                    "time": first_time,
                    "equity": round(float(config.INITIAL_EQUITY), 2),
                    "drawdown_pct": 0.0,
                }
            }

            peak = float(config.INITIAL_EQUITY)
            chronological_trades: list[dict[str, Any]] = []
            for idx, row in tdf.iterrows():
                eq_val = float(row["equity_after"])
                peak = max(peak, eq_val)
                dd_pct = ((peak - eq_val) / peak * 100.0) if peak > 0.0 else 0.0
                t_sec = _to_unix_sec(row["exit_dt"])
                eq_by_time[t_sec] = {
                    "time": t_sec,
                    "equity": round(eq_val, 2),
                    "drawdown_pct": round(dd_pct, 2),
                }
                chronological_trades.append(
                    {
                        "trade_no": idx + 1,
                        "entry_time": row["entry_dt"].strftime("%Y-%m-%d %H:%M"),
                        "exit_time": row["exit_dt"].strftime("%Y-%m-%d %H:%M"),
                        "entry_date": row["entry_dt"].strftime("%Y-%m-%d"),
                        "exit_date": row["exit_dt"].strftime("%Y-%m-%d"),
                        "side": str(row["side"]),
                        "confidence": round(float(row["confidence"]), 3),
                        "risk_pct_used": round(float(row["risk_pct_used"]), 2),
                        "entry_price": round(float(row["entry_price"]), 2),
                        "exit_price": round(float(row["exit_price"]), 2),
                        "sl_price": round(float(row["sl_price"]), 2)
                        if "sl_price" in tdf.columns and pd.notna(row["sl_price"])
                        else None,
                        "tp_price": round(float(row["tp_price"]), 2)
                        if "tp_price" in tdf.columns and pd.notna(row["tp_price"])
                        else None,
                        "exit_reason": str(row["exit_reason"]),
                        "nights_held": int(row["nights_held"]),
                        "swap_usd": round(float(row["swap_usd"]), 2),
                        "pnl_usd": round(float(row["pnl_usd"]), 2),
                        "r_multiple": round(float(row["r_multiple"]), 2),
                        "equity_after": round(eq_val, 2),
                    }
                )

            equity_curve = [eq_by_time[k] for k in sorted(eq_by_time.keys())]
            all_trades = list(reversed(chronological_trades))
            recent_trades = all_trades[:30]

    return {
        "strategy": strategy,
        "strategy_label": spec["label"],
        "baseline_label": spec["baseline_label"],
        "phase": report.get("phase"),
        "generated_at_utc": report.get("generated_at_utc"),
        "oos_span": report.get("oos_span"),
        "oos_classification": report.get("oos_classification"),
        "friction_and_protection": report.get("friction_and_protection"),
        "selected_pure_lgbm_fixed": fixed_summary,
        "selected_pure_lgbm_scaled_same_thr": scaled_summary,
        "unfiltered_ema_adx": report.get(spec["baseline_key"]),
        "fixed_threshold_sweep": report.get("fixed_threshold_sweep", []),
        "scaled_threshold_sweep": report.get("scaled_threshold_sweep", []),
        "top_features": report.get("top_features", []),
        "equity_curve": equity_curve,
        "recent_trades": recent_trades,
        "all_trades": all_trades,
        "all_models_comparison": _build_all_models_comparison(),
    }


@app.get("/api/paper/status")
def api_paper_status() -> dict[str, Any]:
    status = PaperTrader().get_status()
    status["closed_trades"] = _get_closed_paper_trades(limit=30)
    return status


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    """Return live model health, drift metrics, and recent alert history."""
    return PaperTrader().get_health()


@app.post("/api/paper/step")
def api_paper_step(req: PaperStepRequest | None = None) -> dict[str, Any]:
    body = req if req is not None else PaperStepRequest()
    try:
        with _feed_lock:
            trader = PaperTrader(
                db_path=config.PAPER_DB_PATH,
                initial_equity=body.balance,
                risk_pct=body.risk,
            )
            out = trader.run_once(ignore_news=body.ignore_news)
        out["status"]["closed_trades"] = _get_closed_paper_trades(limit=30)
        return {"ok": True, "result": out}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Paper step failed: {exc}") from exc


@app.post("/api/notify/test")
def api_notify_test() -> dict[str, Any]:
    """Send a test Gmail SMTP notification using configured environment credentials."""
    if not is_email_configured():
        raise HTTPException(
            status_code=400,
            detail="Email notification is not configured (SMTP_USER/SMTP_APP_PASSWORD/NOTIFY_EMAIL_TO).",
        )
    try:
        res = send_test_email()
        return {"ok": True, "result": res}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"SMTP delivery failed: {exc}") from exc
