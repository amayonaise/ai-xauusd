"""Unit tests for DEMO-ONLY MT5 local executor safety guards, sizing, and lifecycle."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mt5_executor import MT5DemoTrader


class _FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_PLACED = 10008

    def __init__(
        self,
        trade_mode: int = 0,
        terminal_trade_allowed: bool = True,
        account_trade_allowed: bool = True,
        positions: list | None = None,
    ) -> None:
        self.trade_mode = trade_mode
        self.terminal_trade_allowed = terminal_trade_allowed
        self.account_trade_allowed = account_trade_allowed
        self.positions = list(positions or [])
        self.sent_requests: list[dict] = []

    def initialize(self) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple[int, str]:
        return (1, "ok")

    def account_info(self):
        return SimpleNamespace(
            login=5059632380,
            server="MetaQuotes-Demo",
            company="MetaQuotes Ltd.",
            trade_mode=self.trade_mode,
            currency="USD",
            balance=100000.0,
            equity=100000.0,
            leverage=100,
            trade_allowed=self.account_trade_allowed,
        )

    def terminal_info(self):
        return SimpleNamespace(trade_allowed=self.terminal_trade_allowed)

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return True

    def symbol_info(self, symbol: str):
        return SimpleNamespace(
            digits=2,
            point=0.01,
            trade_contract_size=100.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            filling_mode=3,
        )

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(bid=3609.00, ask=3609.20)

    def positions_get(self, symbol: str | None = None):
        return tuple(self.positions)

    def order_check(self, req: dict):
        return SimpleNamespace(retcode=0, comment="Done")

    def order_send(self, req: dict):
        self.sent_requests.append(req)
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            order=900001 + len(self.sent_requests),
            price=req["price"],
            comment="Request executed",
        )


def _dummy_bundle() -> tuple:
    times = pd.date_range("2026-11-20 00:00", periods=10, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open": np.full(10, 3600.0),
            "high": np.full(10, 3610.0),
            "low": np.full(10, 3590.0),
            "close": np.full(10, 3605.0),
            "tick_volume": np.full(10, 1000),
            "spread": np.full(10, 15),
            "real_volume": np.zeros(10),
        }
    )
    return (df, df, df, {})


def _stub_signal(sig: str = "SELL", sl_dist: float = 25.0) -> dict:
    return {
        "phase": 4.0,
        "strategy": "phase4",
        "strategy_label": "Phase 4 R-Weighted Trend (EMA+ADX MTF)",
        "candle_open_utc": "2026-12-02 06:00 UTC",
        "candle_close_utc": "2026-12-02 07:00 UTC",
        "reference_price": 3609.0,
        "atr_14": sl_dist / 1.5,
        "spread_points": 15,
        "primary_signal": sig if sig in ("BUY", "SELL") else "NONE",
        "signal": sig,
        "status_reason": "Stubbed signal",
        "threshold": 0.50,
        "meta_win_prob": 0.53 if sig in ("BUY", "SELL") else None,
        "setup": {
            "entry_ref": 3609.0,
            "stop_loss": 3609.0 + sl_dist if sig == "SELL" else 3609.0 - sl_dist,
            "take_profit": 3609.0 - 60.0 if sig == "SELL" else 3609.0 + 60.0,
            "sl_distance_usd": sl_dist,
            "tp_distance_usd": 60.0,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 3.6,
            "rr_ratio": 2.4,
            "max_horizon_hours": 48,
            "effective_risk_pct": 1.0,
            "risk_usd": 100.0,
            "suggested_lots": 0.04,
        },
        "top_drivers": [],
    }


def test_refuses_real_account_hard(tmp_path: Path, monkeypatch) -> None:
    fake_mt5 = _FakeMT5(trade_mode=_FakeMT5.ACCOUNT_TRADE_MODE_REAL)
    trader = MT5DemoTrader(db_path=tmp_path / "demo.db", notify=False, mt5_module=fake_mt5)
    monkeypatch.setattr("src.mt5_executor.generate_latest_signal", lambda **kw: _stub_signal("SELL"))

    with pytest.raises(RuntimeError, match="NOT a DEMO account"):
        trader.run_once(market_bundle=_dummy_bundle())
    assert fake_mt5.sent_requests == []


def test_algo_trading_disabled_blocks_execution(tmp_path: Path, monkeypatch) -> None:
    fake_mt5 = _FakeMT5(terminal_trade_allowed=False)
    trader = MT5DemoTrader(db_path=tmp_path / "demo.db", notify=False, mt5_module=fake_mt5)
    monkeypatch.setattr("src.mt5_executor.generate_latest_signal", lambda **kw: _stub_signal("BUY"))

    out = trader.run_once(fixed_lot=0.01, market_bundle=_dummy_bundle())
    assert out["action_taken"] == "ALGO_TRADING_DISABLED"
    assert fake_mt5.sent_requests == []


def test_executes_demo_order_and_deduplicates_candle(tmp_path: Path, monkeypatch) -> None:
    fake_mt5 = _FakeMT5()
    trader = MT5DemoTrader(db_path=tmp_path / "demo.db", notify=False, mt5_module=fake_mt5)
    monkeypatch.setattr("src.mt5_executor.generate_latest_signal", lambda **kw: _stub_signal("SELL"))

    out1 = trader.run_once(fixed_lot=0.01, market_bundle=_dummy_bundle())
    assert out1["action_taken"] == "OPENED_SELL"
    assert out1["newly_logged"] is True
    assert out1["execution"]["ticket"] == 900002
    assert len(fake_mt5.sent_requests) == 1
    req = fake_mt5.sent_requests[0]
    assert req["volume"] == 0.01
    assert req["magic"] == trader.magic
    assert req["price"] == 3609.00
    assert req["sl"] == 3634.00
    assert req["tp"] == 3549.00

    # Same closed candle must be idempotent and send no second order
    out2 = trader.run_once(fixed_lot=0.01, market_bundle=_dummy_bundle())
    assert out2["newly_logged"] is False
    assert out2["action_taken"] == "OPENED_SELL"
    assert len(fake_mt5.sent_requests) == 1


def test_skips_when_open_position_or_max_sl_exceeded(tmp_path: Path, monkeypatch) -> None:
    open_pos = SimpleNamespace(
        ticket=777,
        magic=40402026,
        type=_FakeMT5.ORDER_TYPE_BUY,
        volume=0.01,
        price_open=3600.0,
        sl=3570.0,
        tp=3670.0,
        profit=5.0,
        time=int(datetime(2026, 12, 2, 5, 0, tzinfo=timezone.utc).timestamp()),
    )
    fake_mt5 = _FakeMT5(positions=[open_pos])
    trader = MT5DemoTrader(db_path=tmp_path / "demo1.db", notify=False, mt5_module=fake_mt5)
    monkeypatch.setattr("src.mt5_executor.generate_latest_signal", lambda **kw: _stub_signal("BUY"))

    out_open = trader.run_once(
        fixed_lot=0.01,
        market_bundle=_dummy_bundle(),
        now_utc=datetime(2026, 12, 2, 7, 0, tzinfo=timezone.utc),
    )
    assert out_open["action_taken"] == "SKIPPED_OPEN_POSITION"
    assert fake_mt5.sent_requests == []

    # High SL exceeding max_sl_usd cap
    fake_mt5_clean = _FakeMT5()
    trader2 = MT5DemoTrader(db_path=tmp_path / "demo2.db", notify=False, mt5_module=fake_mt5_clean)
    monkeypatch.setattr(
        "src.mt5_executor.generate_latest_signal", lambda **kw: _stub_signal("SELL", sl_dist=45.0)
    )
    out_sl = trader2.run_once(
        fixed_lot=0.01,
        max_sl_usd=35.0,
        market_bundle=_dummy_bundle(),
    )
    assert out_sl["action_taken"] == "SKIPPED_MAX_SL"
    assert fake_mt5_clean.sent_requests == []


def test_manage_open_positions_closes_timeout_and_weekend(tmp_path: Path) -> None:
    now_tue = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    expired_time = int((now_tue - timedelta(hours=49)).timestamp())
    expired_pos = SimpleNamespace(
        ticket=888,
        magic=40402026,
        type=_FakeMT5.ORDER_TYPE_SELL,
        volume=0.01,
        price_open=3620.0,
        sl=3645.0,
        tp=3560.0,
        profit=10.0,
        time=expired_time,
    )
    fake_mt5 = _FakeMT5(positions=[expired_pos])
    trader = MT5DemoTrader(db_path=tmp_path / "demo_close.db", notify=False, mt5_module=fake_mt5)

    ev_timeout = trader.manage_open_positions(fake_mt5, horizon_hours=48, now_utc=now_tue)
    assert len(ev_timeout) == 1
    assert ev_timeout[0]["reason"] == "TIMEOUT"
    assert ev_timeout[0]["action"] == "CLOSED"
    assert fake_mt5.sent_requests[0]["position"] == 888
    assert fake_mt5.sent_requests[0]["type"] == _FakeMT5.ORDER_TYPE_BUY

    # Weekend cutoff on Friday 20:00 UTC
    now_fri = datetime(2026, 12, 4, 20, 5, tzinfo=timezone.utc)
    recent_pos = SimpleNamespace(
        ticket=889,
        magic=40402026,
        type=_FakeMT5.ORDER_TYPE_BUY,
        volume=0.01,
        price_open=3605.0,
        sl=3580.0,
        tp=3670.0,
        profit=2.0,
        time=int((now_fri - timedelta(hours=3)).timestamp()),
    )
    fake_mt5_fri = _FakeMT5(positions=[recent_pos])
    ev_fri = trader.manage_open_positions(fake_mt5_fri, horizon_hours=48, now_utc=now_fri)
    assert len(ev_fri) == 1
    assert ev_fri[0]["reason"] == "WEEKEND_CLOSE"
    assert ev_fri[0]["action"] == "CLOSED"
    assert fake_mt5_fri.sent_requests[0]["type"] == _FakeMT5.ORDER_TYPE_SELL


def test_non_asia_filter_and_flat_compound_sizing(tmp_path: Path, monkeypatch) -> None:
    fake_mt5 = _FakeMT5()
    trader = MT5DemoTrader(db_path=tmp_path / "demo_asia.db", notify=False, mt5_module=fake_mt5)

    asia_sig = _stub_signal("SELL", sl_dist=25.0)
    asia_sig["candle_open_utc"] = "2026-12-02 02:00 UTC"
    asia_sig["candle_close_utc"] = "2026-12-02 03:00 UTC"
    monkeypatch.setattr("src.mt5_executor.generate_latest_signal", lambda **kw: asia_sig)

    out_asia = trader.run_once(
        fixed_lot=0.01,
        non_asia=True,
        market_bundle=_dummy_bundle(),
    )
    assert out_asia["action_taken"] == "SKIPPED_ASIA_SESSION"
    assert fake_mt5.sent_requests == []

    # Active session 08:00 UTC + flat 10% risk on $500 balance with SL=$25 -> (500*0.10)/(25*100) = 0.02 lot
    captured_kw: dict = {}

    def _mock_london_sig(**kw):
        captured_kw.update(kw)
        sig = _stub_signal("SELL", sl_dist=25.0)
        sig["candle_open_utc"] = "2026-12-02 07:00 UTC"
        sig["candle_close_utc"] = "2026-12-02 08:00 UTC"
        sig["setup"]["effective_risk_pct"] = kw["risk_pct"]
        return sig

    monkeypatch.setattr("src.mt5_executor.generate_latest_signal", _mock_london_sig)

    out_london = trader.run_once(
        fixed_lot=None,
        risk_pct=10.0,
        balance_override=500.0,
        non_asia=True,
        fixed_risk=True,
        market_bundle=_dummy_bundle(),
    )
    assert captured_kw["use_prob_sizing"] is False
    assert out_london["action_taken"] == "OPENED_SELL"
    assert len(fake_mt5.sent_requests) == 1
    assert fake_mt5.sent_requests[0]["volume"] == 0.02
