"""Real-time TwelveData WebSocket price hub and forming H1 candle aggregator."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

import config

logger = logging.getLogger(__name__)

TWELVEDATA_WS_URL = "wss://ws.twelvedata.com/v1/quotes/price"


class LivePriceHub:
    """Maintains a single upstream TwelveData WebSocket stream and fans out SSE updates."""

    def __init__(self, symbol: str = "XAU/USD") -> None:
        self.symbol = symbol
        self._lock = threading.Lock()
        self._price: float | None = None
        self._prev_price: float | None = None
        self._timestamp: int | None = None
        self._status: str = "connecting"
        self._last_error: str | None = None
        self._forming_candle: dict[str, Any] | None = None
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    def seed_forming_candle(self, bar: dict[str, Any] | None) -> None:
        """Seed or reconcile the current-hour forming H1 OHLC candle from REST/cache."""
        if not bar:
            return
        try:
            bar_time = int(bar["time"])
            bar_open = float(bar["open"])
            bar_high = float(bar["high"])
            bar_low = float(bar["low"])
            bar_close = float(bar["close"])
        except (KeyError, TypeError, ValueError):
            return

        with self._lock:
            cur = self._forming_candle
            if cur is None or bar_time > int(cur["time"]):
                self._forming_candle = {
                    "time": bar_time,
                    "open": bar_open,
                    "high": bar_high,
                    "low": bar_low,
                    "close": bar_close,
                }
            elif bar_time == int(cur["time"]):
                # Preserve exact hour open from REST while keeping live tick extremes and latest close.
                cur["open"] = bar_open
                cur["high"] = max(float(cur["high"]), bar_high)
                cur["low"] = min(float(cur["low"]), bar_low)
                if self._price is None:
                    cur["close"] = bar_close

    def on_tick(
        self,
        price: float,
        timestamp: int | float | None = None,
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Ingest a live price tick, update the forming H1 candle, and broadcast snapshot."""
        ts = int(timestamp) if timestamp is not None else int(time.time())
        hour_ts = (ts // 3600) * 3600
        price_f = float(price)

        with self._lock:
            self._prev_price = self._price
            self._price = price_f
            self._timestamp = ts
            self._status = "live"
            self._last_error = None
            if symbol:
                self.symbol = symbol

            cur = self._forming_candle
            if cur is None or hour_ts > int(cur["time"]):
                self._forming_candle = {
                    "time": hour_ts,
                    "open": price_f,
                    "high": price_f,
                    "low": price_f,
                    "close": price_f,
                }
            elif hour_ts == int(cur["time"]):
                cur["high"] = max(float(cur["high"]), price_f)
                cur["low"] = min(float(cur["low"]), price_f)
                cur["close"] = price_f

            snap = self._snapshot_locked()
            subs = list(self._subscribers)

        self._broadcast(subs, snap)
        return snap

    def set_status(self, status: str, error: str | None = None) -> None:
        """Update connection status and notify connected SSE listeners."""
        with self._lock:
            self._status = status
            self._last_error = error
            snap = self._snapshot_locked()
            subs = list(self._subscribers)
        self._broadcast(subs, snap)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of the latest quote & forming candle state."""
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "event": "quote",
            "symbol": self.symbol,
            "price": self._price,
            "prev_price": self._prev_price,
            "timestamp": self._timestamp,
            "status": self._status,
            "forming_candle": dict(self._forming_candle) if self._forming_candle else None,
            "error": self._last_error,
        }

    def _broadcast(
        self,
        subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]],
        payload: dict[str, Any],
    ) -> None:
        for sub_loop, queue in subs:
            if sub_loop.is_closed():
                continue
            sub_loop.call_soon_threadsafe(self._enqueue_latest, queue, payload)

    @staticmethod
    def _enqueue_latest(queue: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    async def subscribe(self, keepalive_sec: float | None = 15.0) -> AsyncIterator[dict[str, Any] | None]:
        """Async generator yielding live quote snapshots (or None for keepalive) to SSE."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        entry = (loop, queue)
        with self._lock:
            self._subscribers.add(entry)
            initial = self._snapshot_locked()
        yield initial
        try:
            while True:
                if keepalive_sec is not None:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=keepalive_sec)
                    except asyncio.TimeoutError:
                        yield None
                        continue
                else:
                    item = await queue.get()
                yield item
        finally:
            with self._lock:
                self._subscribers.discard(entry)

    async def start(self, api_key: str | None = None) -> None:
        """Start the background TwelveData WebSocket client task if configured."""
        if self._task is not None and not self._task.done():
            return

        if config.DATA_PROVIDER != "twelvedata":
            self.set_status("offline", "Live WebSocket only active for TwelveData provider")
            return

        key = (api_key if api_key is not None else config.TWELVEDATA_API_KEY).strip()
        if not key:
            self.set_status("offline", "TWELVEDATA_API_KEY missing")
            return

        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self.set_status("connecting", None)
        self._task = asyncio.create_task(self._run_twelvedata_ws(key), name="twelvedata-ws")

    async def stop(self) -> None:
        """Stop the background WebSocket client task cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_twelvedata_ws(self, api_key: str) -> None:
        import websockets

        backoff = 1.0
        ws_url = f"{TWELVEDATA_WS_URL}?apikey={api_key}"
        assert self._stop_event is not None

        while not self._stop_event.is_set():
            heartbeat_task: asyncio.Task[None] | None = None
            try:
                async with websockets.connect(
                    ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                ) as ws:
                    await ws.send(
                        json.dumps({"action": "subscribe", "params": {"symbols": self.symbol}})
                    )
                    backoff = 1.0

                    async def _heartbeat() -> None:
                        while not self._stop_event.is_set():
                            await asyncio.sleep(10)
                            await ws.send(json.dumps({"action": "heartbeat"}))

                    heartbeat_task = asyncio.create_task(_heartbeat(), name="twelvedata-heartbeat")

                    async for raw_msg in ws:
                        if self._stop_event.is_set():
                            break
                        try:
                            msg = json.loads(raw_msg)
                        except json.JSONDecodeError:
                            continue

                        event = msg.get("event")
                        if event == "price" and "price" in msg:
                            self.on_tick(
                                price=float(msg["price"]),
                                timestamp=msg.get("timestamp"),
                                symbol=str(msg.get("symbol") or self.symbol),
                            )
                        elif event == "subscribe-status":
                            if msg.get("status") != "ok":
                                err = str(msg)
                                logger.warning("TwelveData WS subscribe issue: %s", err)
                                self.set_status("reconnecting", err)
                            elif self._price is None:
                                self.set_status("live", None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.warning("TwelveData WS disconnected (%s); reconnecting in %.1fs", exc, backoff)
                self.set_status("reconnecting", str(exc))
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(30.0, backoff * 2.0)
            finally:
                if heartbeat_task is not None:
                    heartbeat_task.cancel()
                    try:
                        await heartbeat_task
                    except (asyncio.CancelledError, Exception):
                        pass


live_hub = LivePriceHub()
