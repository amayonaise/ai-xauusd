"""Idempotent SQLite paper-trading and forward-test logger for XAUUSD H1."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.data_loader import fetch_latest_bundle
from src.email_notifier import notify_closed_trade, notify_health_alert, notify_signal
from src.health_monitor import evaluate_model_health
from src.signal_engine import generate_latest_signal


class PaperTrader:
    """Tracks live closed-candle signals and simulates forward paper trades in SQLite."""

    def __init__(
        self,
        db_path: Path = config.PAPER_DB_PATH,
        initial_equity: float = config.INITIAL_EQUITY,
        risk_pct: float = config.RISK_PER_TRADE * 100.0,
        strategy: str = config.PAPER_TRADER_DEFAULT_STRATEGY,
        notify: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.initial_equity = float(initial_equity)
        self.risk_pct = float(risk_pct)
        self.strategy = strategy
        self.notify = bool(notify)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candle_open_utc TEXT UNIQUE NOT NULL,
                    candle_close_utc TEXT NOT NULL,
                    logged_at_utc TEXT NOT NULL,
                    reference_price REAL NOT NULL,
                    atr_14 REAL NOT NULL,
                    primary_signal TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    status_reason TEXT NOT NULL,
                    meta_win_prob REAL,
                    threshold REAL NOT NULL,
                    news_blocked INTEGER NOT NULL,
                    action_taken TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_candle_utc TEXT UNIQUE NOT NULL,
                    entry_time_utc TEXT NOT NULL,
                    side TEXT NOT NULL,
                    raw_entry_price REAL NOT NULL,
                    eff_entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    atr_14 REAL NOT NULL,
                    units_oz REAL NOT NULL,
                    lots REAL NOT NULL,
                    spread_usd REAL NOT NULL,
                    confidence REAL NOT NULL,
                    horizon_bars INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    exit_time_utc TEXT,
                    eff_exit_price REAL,
                    exit_reason TEXT,
                    pnl_usd REAL,
                    r_multiple REAL,
                    equity_after REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS health_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fingerprint TEXT UNIQUE NOT NULL,
                    status TEXT NOT NULL,
                    triggers_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    email_sent INTEGER NOT NULL
                )
                """
            )

    def current_equity(self) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT equity_after FROM paper_trades WHERE status = 'CLOSED' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return float(row["equity_after"]) if row is not None else self.initial_equity

    def update_open_trades(self, h1_df: pd.DataFrame) -> list[dict[str, Any]]:
        """Resolve any OPEN paper trades against subsequent closed H1 bars in h1_df."""
        closed_events: list[dict[str, Any]] = []
        if h1_df.empty:
            return closed_events

        h1_sorted = h1_df.sort_values("time").reset_index(drop=True)
        with self._connect() as conn:
            open_rows = conn.execute(
                "SELECT * FROM paper_trades WHERE status = 'OPEN' ORDER BY id ASC"
            ).fetchall()

            equity = self.current_equity()
            for trade in open_rows:
                entry_dt = pd.to_datetime(trade["entry_time_utc"], utc=True)
                sub = h1_sorted.loc[h1_sorted["time"] >= entry_dt].reset_index(drop=True)
                if sub.empty:
                    continue

                horizon = int(trade["horizon_bars"])
                side = str(trade["side"])
                sl_price = float(trade["sl_price"])
                tp_price = float(trade["tp_price"])
                eff_entry = float(trade["eff_entry_price"])
                units_oz = float(trade["units_oz"])
                sl_dist = abs(float(trade["raw_entry_price"]) - sl_price)
                half_cost = float(trade["spread_usd"]) / 2.0 + config.SLIPPAGE_USD_PER_SIDE

                exit_bar = None
                raw_exit = None
                exit_reason = None

                max_bars = min(len(sub), horizon)
                for idx in range(max_bars):
                    bar = sub.iloc[idx]
                    bar_ts = pd.Timestamp(bar["time"]).tz_convert("UTC")
                    hi = float(bar["high"])
                    lo = float(bar["low"])
                    if side == "BUY":
                        hit_sl = lo <= sl_price
                        hit_tp = hi >= tp_price
                    else:
                        hit_sl = hi >= sl_price
                        hit_tp = lo <= tp_price

                    if hit_sl:
                        exit_bar = bar
                        raw_exit = sl_price
                        exit_reason = "SL"
                        break
                    if hit_tp:
                        exit_bar = bar
                        raw_exit = tp_price
                        exit_reason = "TP"
                        break
                    if (
                        config.CLOSE_BEFORE_WEEKEND
                        and bar_ts.day_of_week == 4
                        and bar_ts.hour >= config.FRIDAY_CUTOFF_UTC_HOUR
                    ):
                        exit_bar = bar
                        raw_exit = float(bar["close"])
                        exit_reason = "WEEKEND_CLOSE"
                        break

                if exit_reason is None and len(sub) >= horizon:
                    exit_bar = sub.iloc[horizon - 1]
                    raw_exit = float(exit_bar["close"])
                    exit_reason = "TIMEOUT"

                if exit_reason is None or exit_bar is None or raw_exit is None:
                    continue

                if side == "BUY":
                    eff_exit = raw_exit - half_cost
                    pnl_per_oz = eff_exit - eff_entry
                else:
                    eff_exit = raw_exit + half_cost
                    pnl_per_oz = eff_entry - eff_exit

                exit_bar_ts = pd.Timestamp(exit_bar["time"]).tz_convert("UTC")
                nights_held = max(0, (exit_bar_ts.normalize() - entry_dt.normalize()).days)
                swap_per_oz = nights_held * config.SWAP_USD_PER_OZ_PER_NIGHT
                pnl_per_oz_net = pnl_per_oz - swap_per_oz

                pnl_usd = pnl_per_oz_net * units_oz
                r_mult = pnl_per_oz_net / max(sl_dist, 1e-9)
                equity = max(0.0, equity + pnl_usd)
                exit_time_str = (exit_bar_ts + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M UTC")

                conn.execute(
                    """
                    UPDATE paper_trades
                    SET status = 'CLOSED',
                        exit_time_utc = ?,
                        eff_exit_price = ?,
                        exit_reason = ?,
                        pnl_usd = ?,
                        r_multiple = ?,
                        equity_after = ?
                    WHERE id = ?
                    """,
                    (
                        exit_time_str,
                        round(eff_exit, 4),
                        exit_reason,
                        round(pnl_usd, 2),
                        round(r_mult, 4),
                        round(equity, 2),
                        int(trade["id"]),
                    ),
                )
                closed_events.append(
                    {
                        "trade_id": int(trade["id"]),
                        "side": side,
                        "eff_entry_price": round(float(trade["eff_entry_price"]), 2),
                        "eff_exit_price": round(eff_exit, 2),
                        "exit_reason": exit_reason,
                        "exit_time_utc": exit_time_str,
                        "nights_held": nights_held,
                        "pnl_usd": round(pnl_usd, 2),
                        "r_multiple": round(r_mult, 4),
                        "equity_after": round(equity, 2),
                    }
                )
        return closed_events

    def record_signal_and_maybe_open(
        self,
        signal_result: dict[str, Any],
        latest_spread_points: int | float,
    ) -> dict[str, Any]:
        """Idempotently log signal for candle_open_utc and open a paper trade if eligible."""
        candle_open = str(signal_result["candle_open_utc"])
        candle_close = str(signal_result["candle_close_utc"])
        sig = str(signal_result["signal"])
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        with self._connect() as conn:
            existing_log = conn.execute(
                "SELECT id, action_taken FROM signal_logs WHERE candle_open_utc = ?",
                (candle_open,),
            ).fetchone()
            if existing_log is not None:
                return {
                    "newly_logged": False,
                    "action_taken": str(existing_log["action_taken"]),
                    "opened_trade": None,
                }

            open_trade = conn.execute(
                "SELECT id FROM paper_trades WHERE status = 'OPEN' LIMIT 1"
            ).fetchone()

            opened_trade: dict[str, Any] | None = None
            if sig in ("BUY", "SELL") and open_trade is None:
                equity = self.current_equity()
                setup = signal_result["setup"]
                raw_entry = float(setup["entry_ref"])
                atr_14 = float(signal_result["atr_14"])
                sl_price = float(setup["stop_loss"])
                tp_price = float(setup["take_profit"])
                sl_dist = abs(raw_entry - sl_price)
                eff_risk_pct = float(setup.get("effective_risk_pct", self.risk_pct))

                spread_usd = max(float(latest_spread_points) * config.POINT_VALUE, config.MIN_SPREAD_USD)
                half_cost = spread_usd / 2.0 + config.SLIPPAGE_USD_PER_SIDE
                eff_entry = raw_entry + half_cost if sig == "BUY" else raw_entry - half_cost

                units_by_risk = (equity * (eff_risk_pct / 100.0)) / max(sl_dist, 1e-9)
                max_units = (equity * config.MAX_LEVERAGE) / max(raw_entry, 1e-6)
                units_oz = min(units_by_risk, max_units)
                lots = round(max(0.01, np.floor((units_oz / config.CONTRACT_SIZE_OZ) * 100.0) / 100.0), 2)
                confidence = float(signal_result["meta_win_prob"] or 0.0)
                horizon = int(setup["max_horizon_hours"])

                cur = conn.execute(
                    """
                    INSERT INTO paper_trades (
                        signal_candle_utc, entry_time_utc, side, raw_entry_price, eff_entry_price,
                        sl_price, tp_price, atr_14, units_oz, lots, spread_usd, confidence,
                        horizon_bars, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                    """,
                    (
                        candle_open,
                        candle_close,
                        sig,
                        round(raw_entry, 4),
                        round(eff_entry, 4),
                        round(sl_price, 4),
                        round(tp_price, 4),
                        round(atr_14, 4),
                        round(units_oz, 4),
                        lots,
                        round(spread_usd, 4),
                        round(confidence, 4),
                        horizon,
                    ),
                )
                action_taken = f"OPENED_{sig}"
                opened_trade = {
                    "trade_id": int(cur.lastrowid),
                    "side": sig,
                    "entry_time_utc": candle_close,
                    "eff_entry_price": round(eff_entry, 2),
                    "sl_price": sl_price,
                    "tp_price": tp_price,
                    "lots": lots,
                }
            elif sig in ("BUY", "SELL") and open_trade is not None:
                action_taken = "SKIPPED_OPEN_POSITION"
            else:
                action_taken = "HOLD"

            conn.execute(
                """
                INSERT INTO signal_logs (
                    candle_open_utc, candle_close_utc, logged_at_utc, reference_price,
                    atr_14, primary_signal, signal, status_reason, meta_win_prob,
                    threshold, news_blocked, action_taken
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candle_open,
                    candle_close,
                    now_str,
                    float(signal_result["reference_price"]),
                    float(signal_result["atr_14"]),
                    str(signal_result["primary_signal"]),
                    sig,
                    str(signal_result["status_reason"]),
                    signal_result["meta_win_prob"],
                    float(signal_result["threshold"]),
                    1 if signal_result["news_filter"]["is_blocked"] else 0,
                    action_taken,
                ),
            )

            return {
                "newly_logged": True,
                "action_taken": action_taken,
                "opened_trade": opened_trade,
            }

    def run_once(
        self,
        ignore_news: bool = False,
        offline_news: bool = False,
        threshold_override: float | None = None,
    ) -> dict[str, Any]:
        """Fetch latest MT5 bars, update open trades, evaluate signal, and log to SQLite."""
        market_bundle = fetch_latest_bundle(
            h1_bars=600,
            h4_bars=300,
            d1_bars=150,
            drop_unclosed=True,
        )
        xau_h1 = market_bundle[0]
        closed_trades = self.update_open_trades(xau_h1)

        equity = self.current_equity()
        sig_res = generate_latest_signal(
            balance=equity,
            risk_pct=self.risk_pct,
            threshold_override=threshold_override,
            ignore_news=ignore_news,
            offline_news=offline_news,
            market_bundle=market_bundle,
            strategy=self.strategy,
        )
        log_outcome = self.record_signal_and_maybe_open(
            signal_result=sig_res,
            latest_spread_points=sig_res["spread_points"],
        )

        notifications: list[dict[str, Any]] = []
        if self.notify:
            post_equity = self.current_equity()
            for ct in closed_trades:
                notifications.append(notify_closed_trade(ct, post_equity))
            sig_notif = notify_signal(sig_res, log_outcome)
            if sig_notif.get("sent") or sig_notif.get("reason") not in (
                "unconfigured",
                "duplicate_candle",
                "hold_signal",
            ):
                notifications.append(sig_notif)

        _, health_notif = self.record_and_maybe_notify_health(
            latest_atr_14=float(sig_res["atr_14"])
        )
        if health_notif is not None and (
            health_notif.get("sent")
            or health_notif.get("reason") not in ("unconfigured", "healthy", "notify_disabled")
        ):
            notifications.append(health_notif)

        status = self.get_status()
        return {
            "closed_trades_this_run": closed_trades,
            "signal": sig_res,
            "log_outcome": log_outcome,
            "notifications": notifications,
            "status": status,
        }

    def get_health(self, latest_atr_14: float | None = None) -> dict[str, Any]:
        """Evaluate live model health & drift from SQLite trade/signal history."""
        with self._connect() as conn:
            closed_rows = conn.execute(
                "SELECT id, pnl_usd, equity_after FROM paper_trades WHERE status = 'CLOSED' ORDER BY id ASC"
            ).fetchall()
            atr_rows = conn.execute(
                "SELECT atr_14 FROM signal_logs ORDER BY id DESC LIMIT 24"
            ).fetchall()
            alert_rows = conn.execute(
                "SELECT id, fingerprint, status, triggers_json, created_at_utc, email_sent "
                "FROM health_alerts ORDER BY id DESC LIMIT 5"
            ).fetchall()

        closed_trades = [dict(r) for r in closed_rows]
        recent_atrs = [float(r["atr_14"]) for r in atr_rows if r["atr_14"] is not None]
        if not recent_atrs and latest_atr_14 is not None:
            recent_atrs = [float(latest_atr_14)]

        report_path = (
            config.PHASE42_REPORT_PATH
            if self.strategy == "phase4_sniper"
            else config.PHASE4_REPORT_PATH
        )
        health = evaluate_model_health(
            closed_trades=closed_trades,
            recent_atrs=recent_atrs,
            initial_equity=self.initial_equity,
            current_equity=self.current_equity(),
            report_path=report_path,
        )
        recent_alerts: list[dict[str, Any]] = []
        for row in alert_rows:
            item = dict(row)
            try:
                item["triggers"] = json.loads(item.pop("triggers_json", "[]"))
            except Exception:
                item["triggers"] = []
            recent_alerts.append(item)
        health["recent_alerts"] = recent_alerts
        return health

    def record_and_maybe_notify_health(
        self,
        latest_atr_14: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Deduplicate WARNING/CRITICAL health alerts in SQLite and email once per fingerprint."""
        health = self.get_health(latest_atr_14=latest_atr_14)
        fp = str(health.get("alert_fingerprint") or "")
        if health["status"] not in ("WARNING", "CRITICAL") or not fp:
            return health, None

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM health_alerts WHERE fingerprint = ?",
                (fp,),
            ).fetchone()
            if existing is not None:
                return health, None

        notif = (
            notify_health_alert(health)
            if self.notify
            else {"sent": False, "reason": "notify_disabled"}
        )
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO health_alerts (
                    fingerprint, status, triggers_json, created_at_utc, email_sent
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    fp,
                    str(health["status"]),
                    json.dumps(health["triggers"]),
                    now_str,
                    1 if notif.get("sent") else 0,
                ),
            )
        health["recent_alerts"] = self.get_health(latest_atr_14=latest_atr_14)["recent_alerts"]
        return health, notif

    def get_status(self) -> dict[str, Any]:
        """Read current forward-test performance, open trade, and recent logs from SQLite."""
        with self._connect() as conn:
            open_row = conn.execute(
                "SELECT * FROM paper_trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            closed_rows = conn.execute(
                "SELECT * FROM paper_trades WHERE status = 'CLOSED' ORDER BY id ASC"
            ).fetchall()
            recent_logs = conn.execute(
                "SELECT * FROM signal_logs ORDER BY id DESC LIMIT 5"
            ).fetchall()
            total_logs = int(conn.execute("SELECT COUNT(*) FROM signal_logs").fetchone()[0])

        equity = self.current_equity()
        if closed_rows:
            pnls = np.array([float(r["pnl_usd"]) for r in closed_rows], dtype=float)
            wins = pnls[pnls > 0.0]
            losses = pnls[pnls < 0.0]
            gp = float(wins.sum()) if len(wins) else 0.0
            gl = float(np.abs(losses.sum())) if len(losses) else 0.0
            pf = gp / gl if gl > 0.0 else (99.0 if gp > 0.0 else 0.0)
            eq_series = np.concatenate([[self.initial_equity], [float(r["equity_after"]) for r in closed_rows]])
            peaks = np.maximum.accumulate(eq_series)
            max_dd_pct = float(np.max((peaks - eq_series) / np.maximum(peaks, 1e-9)) * 100.0)
            summary = {
                "closed_trades": len(closed_rows),
                "win_rate": round(float((pnls > 0.0).mean()), 4),
                "profit_factor": round(pf, 3),
                "net_pnl_usd": round(float(pnls.sum()), 2),
                "total_return_pct": round(((equity / self.initial_equity) - 1.0) * 100.0, 2),
                "max_drawdown_pct": round(max_dd_pct, 2),
            }
        else:
            summary = {
                "closed_trades": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "net_pnl_usd": 0.0,
                "total_return_pct": 0.0,
                "max_drawdown_pct": 0.0,
            }

        return {
            "db_path": str(self.db_path),
            "initial_equity": self.initial_equity,
            "current_equity": round(equity, 2),
            "total_signal_logs": total_logs,
            "open_trade": dict(open_row) if open_row is not None else None,
            "closed_summary": summary,
            "recent_logs": [dict(r) for r in recent_logs],
            "model_health": self.get_health(),
        }
