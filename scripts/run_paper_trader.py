"""CLI runner for the Phase 3 SQLite paper-trading and forward-test logger."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.generate_signal import print_signal_summary
from src.email_notifier import send_test_email
from src.paper_trader import PaperTrader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4 XAUUSD H1 paper-trading logger.")
    parser.add_argument("--status", action="store_true", help="Print offline SQLite paper-trading status only.")
    parser.add_argument("--test-email", action="store_true", help="Send a test Gmail notification and exit.")
    parser.add_argument("--loop", action="store_true", help="Run continuously, polling after each H1 candle close.")
    parser.add_argument("--balance", type=float, default=config.INITIAL_EQUITY, help="Initial paper equity (default: 10000).")
    parser.add_argument("--risk", type=float, default=config.RISK_PER_TRADE * 100.0, help="Risk per trade in percent (default: 1.0).")
    parser.add_argument("--threshold", type=float, default=None, help="Optional Meta-AI threshold override.")
    parser.add_argument("--ignore-news", action="store_true", help="Ignore USD high-impact news blackout.")
    parser.add_argument("--offline-news", action="store_true", help="Use cached/CSV calendar without network fetch.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    return parser.parse_args()


def _print_status(status: dict) -> None:
    cs = status["closed_summary"]
    print("\n=== PAPER TRADING STATUS ===")
    print(f"Database         : {status['db_path']}")
    print(f"Equity           : ${status['current_equity']:.2f} (Initial: ${status['initial_equity']:.2f}, Ret: {cs['total_return_pct']:+.2f}%)")
    print(
        f"Closed Trades    : {cs['closed_trades']} | WinRate={cs['win_rate']*100:.1f}% | "
        f"PF={cs['profit_factor']:.2f} | Net=${cs['net_pnl_usd']:+.2f} | MaxDD={cs['max_drawdown_pct']:.2f}%"
    )
    if status["open_trade"] is not None:
        ot = status["open_trade"]
        print(
            f"Open Position    : #{ot['id']} {ot['side']} {ot['lots']:.2f} lots @ {ot['eff_entry_price']:.2f} "
            f"(SL={ot['sl_price']:.2f}, TP={ot['tp_price']:.2f}, opened={ot['entry_time_utc']})"
        )
    else:
        print("Open Position    : NONE")

    print(f"Signal Logs      : {status['total_signal_logs']} total")
    for row in status["recent_logs"]:
        prob_s = f"{row['meta_win_prob']:.3f}" if row["meta_win_prob"] is not None else "  n/a"
        print(
            f"  {row['candle_open_utc']} | px={row['reference_price']:>7.2f} | prim={row['primary_signal']:<4} | "
            f"sig={row['signal']:<4} | p={prob_s} | act={row['action_taken']}"
        )


def main() -> int:
    args = parse_args()
    if args.test_email:
        res = send_test_email()
        print(json.dumps(res, indent=2))
        return 0

    trader = PaperTrader(
        db_path=config.PAPER_DB_PATH,
        initial_equity=args.balance,
        risk_pct=args.risk,
    )

    if args.status:
        st = trader.get_status()
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            _print_status(st)
        return 0

    if not args.loop:
        out = trader.run_once(
            ignore_news=args.ignore_news,
            offline_news=args.offline_news,
            threshold_override=args.threshold,
        )
        if args.json:
            print(json.dumps(out, indent=2))
            return 0
        print_signal_summary(out["signal"])
        print(
            f"\nPaper Log Outcome: newly_logged={out['log_outcome']['newly_logged']}, "
            f"action={out['log_outcome']['action_taken']}"
        )
        if out["closed_trades_this_run"]:
            for ct in out["closed_trades_this_run"]:
                print(
                    f"Closed Paper Trade #{ct['trade_id']} ({ct['side']}): {ct['exit_reason']} "
                    f"PnL=${ct['pnl_usd']:+.2f} ({ct['r_multiple']:+.2f}R) -> Equity=${ct['equity_after']:.2f}"
                )
        _print_status(out["status"])
        return 0

    print("Starting Phase 3 paper-trader loop (polling after each H1 close; Ctrl+C to stop)...")
    try:
        while True:
            out = trader.run_once(
                ignore_news=args.ignore_news,
                offline_news=args.offline_news,
                threshold_override=args.threshold,
            )
            now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            sig = out["signal"]
            print(
                f"[{now_s}] Candle={sig['candle_open_utc']} | Signal={sig['signal']} ({sig['status_reason']}) | "
                f"Action={out['log_outcome']['action_taken']} | Equity=${out['status']['current_equity']:.2f}"
            )
            now_utc = datetime.now(timezone.utc)
            next_hour = (now_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1, seconds=15))
            sleep_sec = max(15.0, (next_hour - now_utc).total_seconds())
            time.sleep(sleep_sec)
    except KeyboardInterrupt:
        print("\nPaper trader stopped by user.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
