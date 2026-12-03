"""Safe, DEMO-ONLY MetaTrader 5 local auto-trading executor for XAUUSD H1 Phase 4."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.data_loader import fetch_latest_bundle
from src.email_notifier import notify_signal
from src.signal_engine import generate_latest_signal

try:
    import MetaTrader5 as _default_mt5
except ImportError:
    _default_mt5 = None  # type: ignore[assignment]


class MT5DemoTrader:
    """Executes Phase 4 AI signals strictly on a local MT5 DEMO account with SQLite idempotency."""

    def __init__(
        self,
        db_path: Path = config.MT5_DEMO_DB_PATH,
        symbol: str = config.PRIMARY_SYMBOL,
        strategy: str = config.PAPER_TRADER_DEFAULT_STRATEGY,
        magic: int = config.MT5_DEMO_MAGIC,
        deviation: int = config.MT5_DEMO_DEVIATION_PTS,
        notify: bool = True,
        mt5_module: Any = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.symbol = str(symbol)
        self.strategy = str(strategy)
        self.magic = int(magic)
        self.deviation = int(deviation)
        self.notify = bool(notify)
        self._injected_mt5 = mt5_module
        self._mt5 = mt5_module if mt5_module is not None else _default_mt5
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
                CREATE TABLE IF NOT EXISTS mt5_execution_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candle_open_utc TEXT UNIQUE NOT NULL,
                    candle_close_utc TEXT NOT NULL,
                    logged_at_utc TEXT NOT NULL,
                    reference_price REAL NOT NULL,
                    atr_14 REAL NOT NULL,
                    signal TEXT NOT NULL,
                    meta_win_prob REAL,
                    threshold REAL NOT NULL,
                    action_taken TEXT NOT NULL,
                    ticket INTEGER,
                    lots REAL,
                    entry_price REAL,
                    sl_price REAL,
                    tp_price REAL,
                    retcode INTEGER,
                    comment TEXT
                )
                """
            )

    def _require_mt5(self) -> Any:
        if self._mt5 is None:
            raise RuntimeError("MetaTrader5 package is unavailable on this platform.")
        return self._mt5

    def _mt5_open(self) -> Any:
        mt5 = self._require_mt5()
        if not mt5.initialize():
            raise RuntimeError(f"mt5.initialize() failed: {mt5.last_error()}")
        return mt5

    def _mt5_close(self, mt5: Any) -> None:
        if self._injected_mt5 is None:
            mt5.shutdown()

    def inspect_mt5_account(self, mt5: Any) -> dict[str, Any]:
        """Verify MT5 connection and enforce DEMO-only trade_mode guard."""
        acc = mt5.account_info()
        if acc is None:
            raise RuntimeError(f"Failed to read MT5 account_info(): {mt5.last_error()}")
        term = mt5.terminal_info()
        if term is None:
            raise RuntimeError(f"Failed to read MT5 terminal_info(): {mt5.last_error()}")

        demo_code = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        if int(acc.trade_mode) != int(demo_code):
            raise RuntimeError(
                f"REFUSED: MT5 account {acc.login} ({acc.server}) is NOT a DEMO account "
                f"(trade_mode={acc.trade_mode})."
            )

        algo_enabled = bool(getattr(term, "trade_allowed", False)) and bool(
            getattr(acc, "trade_allowed", False)
        )
        return {
            "login": int(acc.login),
            "server": str(acc.server),
            "company": str(getattr(acc, "company", "")),
            "trade_mode": "DEMO",
            "currency": str(getattr(acc, "currency", "USD")),
            "balance": round(float(acc.balance), 2),
            "equity": round(float(acc.equity), 2),
            "leverage": int(getattr(acc, "leverage", 0)),
            "terminal_trade_allowed": bool(getattr(term, "trade_allowed", False)),
            "account_trade_allowed": bool(getattr(acc, "trade_allowed", False)),
            "algo_trading_enabled": algo_enabled,
        }

    def _select_filling_mode(self, mt5: Any, sym_info: Any) -> int:
        filling_mask = int(getattr(sym_info, "filling_mode", 0))
        if filling_mask & 2:
            return int(getattr(mt5, "ORDER_FILLING_IOC", 1))
        if filling_mask & 1:
            return int(getattr(mt5, "ORDER_FILLING_FOK", 0))
        return int(getattr(mt5, "ORDER_FILLING_RETURN", 2))

    def _normalize_lots(
        self,
        raw_lots: float,
        sym_info: Any,
    ) -> float:
        vol_min = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
        vol_max = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
        vol_step = float(getattr(sym_info, "volume_step", 0.01) or 0.01)

        steps = math.floor((max(raw_lots, vol_min) + 1e-9) / vol_step)
        lots = max(vol_min, min(vol_max, steps * vol_step))
        return round(lots, 2)

    def _get_open_ai_positions(self, mt5: Any) -> list[Any]:
        rows = mt5.positions_get(symbol=self.symbol)
        if not rows:
            return []
        return [p for p in rows if int(getattr(p, "magic", -1)) == self.magic]

    def manage_open_positions(
        self,
        mt5: Any,
        horizon_hours: int = config.HORIZON_BARS,
        now_utc: datetime | None = None,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Close open AI positions exceeding horizon timeout or Friday weekend cutoff."""
        now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)

        acct = self.inspect_mt5_account(mt5)
        positions = self._get_open_ai_positions(mt5)
        if not positions:
            return []

        mt5.symbol_select(self.symbol, True)
        sym_info = mt5.symbol_info(self.symbol)
        tick = mt5.symbol_info_tick(self.symbol)
        if sym_info is None or tick is None:
            raise RuntimeError(f"Missing MT5 symbol/tick info for {self.symbol}")

        filling_mode = self._select_filling_mode(mt5, sym_info)
        buy_type = int(getattr(mt5, "ORDER_TYPE_BUY", 0))
        sell_type = int(getattr(mt5, "ORDER_TYPE_SELL", 1))
        deal_action = int(getattr(mt5, "TRADE_ACTION_DEAL", 1))
        gtc_time = int(getattr(mt5, "ORDER_TIME_GTC", 0))
        done_code = int(getattr(mt5, "TRADE_RETCODE_DONE", 10009))
        placed_code = int(getattr(mt5, "TRADE_RETCODE_PLACED", 10008))

        events: list[dict[str, Any]] = []
        for pos in positions:
            open_dt = datetime.fromtimestamp(int(pos.time), tz=timezone.utc)
            hours_held = (now_dt - open_dt).total_seconds() / 3600.0
            is_weekend_cutoff = bool(
                config.CLOSE_BEFORE_WEEKEND
                and (
                    now_dt.weekday() >= 5
                    or (now_dt.weekday() == 4 and now_dt.hour >= config.FRIDAY_CUTOFF_UTC_HOUR)
                )
            )
            reason = None
            if is_weekend_cutoff:
                reason = "WEEKEND_CLOSE"
            elif hours_held >= float(horizon_hours):
                reason = "TIMEOUT"

            if reason is None:
                continue

            if dry_run:
                events.append(
                    {
                        "ticket": int(pos.ticket),
                        "reason": reason,
                        "action": "DRY_RUN_WOULD_CLOSE",
                        "hours_held": round(hours_held, 2),
                    }
                )
                continue

            if not acct["algo_trading_enabled"]:
                events.append(
                    {
                        "ticket": int(pos.ticket),
                        "reason": reason,
                        "action": "ALGO_TRADING_DISABLED",
                        "message": "Aktifkan tombol 'Algo Trading' di toolbar MetaTrader 5 untuk menutup posisi otomatis.",
                    }
                )
                continue

            is_pos_buy = int(pos.type) == buy_type
            close_type = sell_type if is_pos_buy else buy_type
            close_price = float(tick.bid if is_pos_buy else tick.ask)

            req = {
                "action": deal_action,
                "symbol": self.symbol,
                "volume": float(pos.volume),
                "type": close_type,
                "position": int(pos.ticket),
                "price": close_price,
                "deviation": self.deviation,
                "magic": self.magic,
                "comment": f"Phase4 {reason}",
                "type_time": gtc_time,
                "type_filling": filling_mode,
            }
            res = mt5.order_send(req)
            retcode = int(getattr(res, "retcode", -1)) if res is not None else -1
            events.append(
                {
                    "ticket": int(pos.ticket),
                    "reason": reason,
                    "action": "CLOSED" if retcode in (done_code, placed_code) else "CLOSE_FAILED",
                    "retcode": retcode,
                    "comment": str(getattr(res, "comment", "")) if res is not None else "order_send returned None",
                    "close_price": close_price,
                }
            )
        return events

    def _log_execution(
        self,
        signal_res: dict[str, Any],
        action_taken: str,
        ticket: int | None = None,
        lots: float | None = None,
        entry_price: float | None = None,
        sl_price: float | None = None,
        tp_price: float | None = None,
        retcode: int | None = None,
        comment: str | None = None,
    ) -> None:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mt5_execution_logs (
                    candle_open_utc, candle_close_utc, logged_at_utc, reference_price, atr_14,
                    signal, meta_win_prob, threshold, action_taken, ticket, lots,
                    entry_price, sl_price, tp_price, retcode, comment
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(signal_res["candle_open_utc"]),
                    str(signal_res["candle_close_utc"]),
                    now_str,
                    float(signal_res["reference_price"]),
                    float(signal_res["atr_14"]),
                    str(signal_res["signal"]),
                    signal_res.get("meta_win_prob"),
                    float(signal_res["threshold"]),
                    action_taken,
                    ticket,
                    lots,
                    entry_price,
                    sl_price,
                    tp_price,
                    retcode,
                    comment,
                ),
            )

    def run_once(
        self,
        fixed_lot: float | None = 0.01,
        risk_pct: float = config.RISK_PER_TRADE * 100.0,
        balance_override: float | None = None,
        threshold_override: float | None = None,
        max_sl_usd: float | None = None,
        non_asia: bool = False,
        fixed_risk: bool = False,
        ignore_news: bool = False,
        offline_news: bool = False,
        dry_run: bool = False,
        market_bundle: tuple[Any, ...] | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Fetch live local MT5 data, evaluate Phase 4 signal, and trade DEMO safely."""
        if market_bundle is None:
            bundle = fetch_latest_bundle(
                h1_bars=600,
                h4_bars=300,
                d1_bars=150,
                drop_unclosed=True,
                provider="mt5",
            )
        else:
            bundle = market_bundle

        mt5 = self._mt5_open()
        try:
            acct = self.inspect_mt5_account(mt5)
            effective_balance = float(balance_override) if balance_override is not None else float(acct["equity"])

            sig_res = generate_latest_signal(
                balance=effective_balance,
                risk_pct=float(risk_pct),
                threshold_override=threshold_override,
                ignore_news=ignore_news,
                offline_news=offline_news,
                use_prob_sizing=not fixed_risk,
                market_bundle=bundle,
                strategy=self.strategy,
            )
            setup = sig_res["setup"]
            horizon_hours = int(setup.get("max_horizon_hours", config.HORIZON_BARS))
            closed_events = self.manage_open_positions(
                mt5,
                horizon_hours=horizon_hours,
                now_utc=now_utc,
                dry_run=dry_run,
            )

            candle_open = str(sig_res["candle_open_utc"])
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT id, action_taken FROM mt5_execution_logs WHERE candle_open_utc = ?",
                    (candle_open,),
                ).fetchone()

            if existing is not None and not dry_run:
                return {
                    "account": acct,
                    "signal": sig_res,
                    "closed_events": closed_events,
                    "newly_logged": False,
                    "action_taken": str(existing["action_taken"]),
                    "order_preview": None,
                    "execution": None,
                    "notification": None,
                }

            sig = str(sig_res["signal"])
            open_ai_positions = self._get_open_ai_positions(mt5)

            mt5.symbol_select(self.symbol, True)
            sym_info = mt5.symbol_info(self.symbol)
            tick = mt5.symbol_info_tick(self.symbol)
            if sym_info is None or tick is None:
                raise RuntimeError(f"Failed to read MT5 symbol/tick info for {self.symbol}")

            digits = int(getattr(sym_info, "digits", 2))
            sl_dist = float(setup["sl_distance_usd"])
            tp_dist = float(setup["tp_distance_usd"])

            if fixed_lot is not None and fixed_lot > 0.0:
                lots = self._normalize_lots(float(fixed_lot), sym_info)
            else:
                eff_risk_pct = float(setup.get("effective_risk_pct", risk_pct))
                contract_sz = float(getattr(sym_info, "trade_contract_size", config.CONTRACT_SIZE_OZ) or config.CONTRACT_SIZE_OZ)
                raw_lots = (effective_balance * (eff_risk_pct / 100.0)) / max(sl_dist * contract_sz, 1e-9)
                lots = self._normalize_lots(raw_lots, sym_info)

            contract_sz = float(getattr(sym_info, "trade_contract_size", config.CONTRACT_SIZE_OZ) or config.CONTRACT_SIZE_OZ)
            est_sl_usd = sl_dist * lots * contract_sz

            # Compute preview entry/SL/TP even on HOLD for visibility
            preview_is_buy = sig == "BUY"
            live_entry = float(tick.ask if preview_is_buy else tick.bid)
            live_sl = round(live_entry - sl_dist, digits) if preview_is_buy else round(live_entry + sl_dist, digits)
            live_tp = round(live_entry + tp_dist, digits) if preview_is_buy else round(live_entry - tp_dist, digits)
            order_preview = {
                "symbol": self.symbol,
                "side": sig,
                "lots": lots,
                "entry_price": round(live_entry, digits),
                "sl_price": live_sl if sig in ("BUY", "SELL") else None,
                "tp_price": live_tp if sig in ("BUY", "SELL") else None,
                "est_sl_usd": round(est_sl_usd, 2),
                "magic": self.magic,
                "algo_trading_enabled": acct["algo_trading_enabled"],
            }

            if sig not in ("BUY", "SELL"):
                action_taken = "HOLD"
                if not dry_run:
                    self._log_execution(sig_res, action_taken=action_taken)
                return {
                    "account": acct,
                    "signal": sig_res,
                    "closed_events": closed_events,
                    "newly_logged": not dry_run,
                    "action_taken": action_taken,
                    "order_preview": order_preview,
                    "execution": None,
                    "notification": None,
                }

            if non_asia:
                entry_dt = pd.to_datetime(sig_res["candle_close_utc"], utc=True)
                if entry_dt.hour < 7:
                    action_taken = "SKIPPED_ASIA_SESSION"
                    msg = f"Asian session entry ({entry_dt.strftime('%H:%M UTC')}) skipped by --non-asia"
                    if not dry_run:
                        self._log_execution(sig_res, action_taken=action_taken, lots=lots, comment=msg)
                    return {
                        "account": acct,
                        "signal": sig_res,
                        "closed_events": closed_events,
                        "newly_logged": not dry_run,
                        "action_taken": action_taken,
                        "order_preview": order_preview,
                        "execution": {"reason": msg},
                        "notification": None,
                    }

            if open_ai_positions:
                action_taken = "SKIPPED_OPEN_POSITION"
                if not dry_run:
                    self._log_execution(sig_res, action_taken=action_taken, lots=lots)
                return {
                    "account": acct,
                    "signal": sig_res,
                    "closed_events": closed_events,
                    "newly_logged": not dry_run,
                    "action_taken": action_taken,
                    "order_preview": order_preview,
                    "execution": {"open_positions": len(open_ai_positions)},
                    "notification": None,
                }

            if max_sl_usd is not None and est_sl_usd > float(max_sl_usd):
                action_taken = "SKIPPED_MAX_SL"
                msg = f"Est SL ${est_sl_usd:.2f} > max_sl_usd ${float(max_sl_usd):.2f}"
                if not dry_run:
                    self._log_execution(sig_res, action_taken=action_taken, lots=lots, comment=msg)
                return {
                    "account": acct,
                    "signal": sig_res,
                    "closed_events": closed_events,
                    "newly_logged": not dry_run,
                    "action_taken": action_taken,
                    "order_preview": order_preview,
                    "execution": {"reason": msg},
                    "notification": None,
                }

            order_type = int(getattr(mt5, "ORDER_TYPE_BUY", 0) if sig == "BUY" else getattr(mt5, "ORDER_TYPE_SELL", 1))
            req = {
                "action": int(getattr(mt5, "TRADE_ACTION_DEAL", 1)),
                "symbol": self.symbol,
                "volume": lots,
                "type": order_type,
                "price": round(live_entry, digits),
                "sl": live_sl,
                "tp": live_tp,
                "deviation": self.deviation,
                "magic": self.magic,
                "comment": f"Phase4 {self.strategy}",
                "type_time": int(getattr(mt5, "ORDER_TIME_GTC", 0)),
                "type_filling": self._select_filling_mode(mt5, sym_info),
            }

            if dry_run:
                check_res = mt5.order_check(req) if acct["algo_trading_enabled"] else None
                return {
                    "account": acct,
                    "signal": sig_res,
                    "closed_events": closed_events,
                    "newly_logged": False,
                    "action_taken": "DRY_RUN_READY",
                    "order_preview": order_preview,
                    "execution": {
                        "dry_run": True,
                        "request": req,
                        "order_check_retcode": int(getattr(check_res, "retcode", -1)) if check_res is not None else None,
                        "order_check_comment": str(getattr(check_res, "comment", "")) if check_res is not None else "Algo Trading disabled in MT5 toolbar (preview only)",
                    },
                    "notification": None,
                }

            if not acct["algo_trading_enabled"]:
                action_taken = "ALGO_TRADING_DISABLED"
                msg = "Tombol 'Algo Trading' di MetaTrader 5 masih nonaktif (terminal.trade_allowed=False)."
                return {
                    "account": acct,
                    "signal": sig_res,
                    "closed_events": closed_events,
                    "newly_logged": False,
                    "action_taken": action_taken,
                    "order_preview": order_preview,
                    "execution": {"reason": msg},
                    "notification": None,
                }

            check_res = mt5.order_check(req)
            if check_res is not None and int(getattr(check_res, "retcode", 0)) not in (0, int(getattr(mt5, "TRADE_RETCODE_DONE", 10009))):
                retcode = int(getattr(check_res, "retcode", -1))
                comment = str(getattr(check_res, "comment", "order_check failed"))
                self._log_execution(
                    sig_res,
                    action_taken="ORDER_CHECK_FAILED",
                    lots=lots,
                    entry_price=req["price"],
                    sl_price=live_sl,
                    tp_price=live_tp,
                    retcode=retcode,
                    comment=comment,
                )
                return {
                    "account": acct,
                    "signal": sig_res,
                    "closed_events": closed_events,
                    "newly_logged": True,
                    "action_taken": "ORDER_CHECK_FAILED",
                    "order_preview": order_preview,
                    "execution": {"retcode": retcode, "comment": comment},
                    "notification": None,
                }

            send_res = mt5.order_send(req)
            retcode = int(getattr(send_res, "retcode", -1)) if send_res is not None else -1
            done_code = int(getattr(mt5, "TRADE_RETCODE_DONE", 10009))
            placed_code = int(getattr(mt5, "TRADE_RETCODE_PLACED", 10008))
            ticket = int(getattr(send_res, "order", 0) or 0) if send_res is not None else 0
            exec_px = float(getattr(send_res, "price", 0.0) or req["price"]) if send_res is not None else req["price"]
            comment = str(getattr(send_res, "comment", "")) if send_res is not None else "order_send returned None"

            if retcode in (done_code, placed_code):
                action_taken = f"OPENED_{sig}"
            else:
                action_taken = "ORDER_SEND_FAILED"

            self._log_execution(
                sig_res,
                action_taken=action_taken,
                ticket=ticket or None,
                lots=lots,
                entry_price=round(exec_px, digits),
                sl_price=live_sl,
                tp_price=live_tp,
                retcode=retcode,
                comment=comment,
            )

            notif = None
            if self.notify and action_taken in ("OPENED_BUY", "OPENED_SELL"):
                notif = notify_signal(
                    sig_res,
                    {"newly_logged": True, "action_taken": f"MT5 DEMO #{ticket} ({action_taken})"},
                )

            return {
                "account": acct,
                "signal": sig_res,
                "closed_events": closed_events,
                "newly_logged": True,
                "action_taken": action_taken,
                "order_preview": order_preview,
                "execution": {
                    "ticket": ticket,
                    "retcode": retcode,
                    "comment": comment,
                    "price": round(exec_px, digits),
                    "lots": lots,
                    "sl": live_sl,
                    "tp": live_tp,
                },
                "notification": notif,
            }
        finally:
            self._mt5_close(mt5)

    def get_status(self) -> dict[str, Any]:
        """Return live MT5 demo account status, open AI positions, and recent SQLite logs."""
        mt5 = self._mt5_open()
        try:
            acct = self.inspect_mt5_account(mt5)
            positions = self._get_open_ai_positions(mt5)
            open_pos_list = [
                {
                    "ticket": int(p.ticket),
                    "side": "BUY" if int(p.type) == int(getattr(mt5, "ORDER_TYPE_BUY", 0)) else "SELL",
                    "lots": float(p.volume),
                    "price_open": float(p.price_open),
                    "sl": float(p.sl),
                    "tp": float(p.tp),
                    "profit": round(float(p.profit), 2),
                    "open_time_utc": datetime.fromtimestamp(int(p.time), tz=timezone.utc).strftime(
                        "%Y-%m-%d %H:%M UTC"
                    ),
                }
                for p in positions
            ]
        finally:
            self._mt5_close(mt5)

        with self._connect() as conn:
            logs = conn.execute(
                "SELECT * FROM mt5_execution_logs ORDER BY id DESC LIMIT 10"
            ).fetchall()
            total_logs = int(conn.execute("SELECT COUNT(*) FROM mt5_execution_logs").fetchone()[0])

        return {
            "db_path": str(self.db_path),
            "magic": self.magic,
            "account": acct,
            "open_positions": open_pos_list,
            "total_logs": total_logs,
            "recent_logs": [dict(r) for r in logs],
        }
