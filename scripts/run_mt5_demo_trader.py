"""CLI runner for the local MetaTrader 5 DEMO-only XAUUSD H1 Phase 4 auto-trader."""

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
from src.mt5_executor import MT5DemoTrader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local MetaTrader 5 DEMO-only auto-trader (Phase 4 XAUUSD H1)."
    )
    parser.add_argument("--status", action="store_true", help="Show MT5 demo account, positions, and logs.")
    parser.add_argument("--dry-run", action="store_true", help="Preview order plan from live MT5 without executing.")
    parser.add_argument("--loop", action="store_true", help="Run continuously, polling after each H1 candle close.")
    parser.add_argument("--fixed-lot", type=float, default=0.01, help="Fixed lot size (default: 0.01; 0 = risk-based).")
    parser.add_argument("--risk", type=float, default=config.RISK_PER_TRADE * 100.0, help="Risk pct when fixed-lot=0.")
    parser.add_argument("--balance", type=float, default=None, help="Optional virtual balance override for sizing.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional Meta-AI threshold (e.g. 0.52).")
    parser.add_argument(
        "--strategy",
        type=str,
        default=config.PAPER_TRADER_DEFAULT_STRATEGY,
        help="Strategy key (default: phase4_sniper = Phase 4.2 Bag10+Temp Sniper).",
    )
    parser.add_argument("--max-sl-usd", type=float, default=None, help="Skip trade if estimated SL USD exceeds cap.")
    parser.add_argument("--non-asia", action="store_true", help="Skip entries during Asian session (00:00-06:59 UTC); allow 07:00-23:59 UTC only.")
    parser.add_argument("--fixed-risk", action="store_true", help="Use flat risk%% compounding (disable 0.5x-1.5x prob scaling) when --fixed-lot 0.")
    parser.add_argument("--ignore-news", action="store_true", help="Ignore USD high-impact news blackout.")
    parser.add_argument("--no-notify", action="store_true", help="Disable Gmail notifications.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    return parser.parse_args()


def _print_status(st: dict) -> None:
    acct = st["account"]
    print("\n=== MT5 DEMO ACCOUNT STATUS ===")
    print(f"Login / Server   : {acct['login']} ({acct['server']}) [{acct['trade_mode']}]")
    print(f"Balance / Equity : ${acct['balance']:.2f} / ${acct['equity']:.2f} (Lev 1:{acct['leverage']})")
    print(
        f"Algo Trading     : {'ENABLED' if acct['algo_trading_enabled'] else 'DISABLED (aktifkan tombol Algo Trading di MT5!)'}"
    )
    print(f"SQLite Ledger    : {st['db_path']} ({st['total_logs']} logs)")
    if st["open_positions"]:
        for p in st["open_positions"]:
            print(
                f"Open Position    : #{p['ticket']} {p['side']} {p['lots']:.2f} lots @ {p['price_open']:.2f} "
                f"(SL={p['sl']:.2f}, TP={p['tp']:.2f}, PnL=${p['profit']:+.2f})"
            )
    else:
        print("Open Position    : NONE")

    if st["recent_logs"]:
        print("Recent Executions:")
        for r in st["recent_logs"][:5]:
            print(
                f"  {r['candle_open_utc']} | sig={r['signal']:<4} | p={r['meta_win_prob'] if r['meta_win_prob'] is not None else 'n/a'} "
                f"| act={r['action_taken']} | ticket={r['ticket']}"
            )


def _print_run_result(out: dict) -> None:
    acct = out["account"]
    print(
        f"\nMT5 Account      : {acct['login']} ({acct['server']}) [{acct['trade_mode']}] | "
        f"Equity=${acct['equity']:.2f} | Algo={'ON' if acct['algo_trading_enabled'] else 'OFF'}"
    )
    print_signal_summary(out["signal"])
    if out.get("order_preview"):
        op = out["order_preview"]
        print(
            f"\nOrder Preview    : {op['symbol']} {op['side']} {op['lots']:.2f} lot @ {op['entry_price']:.2f} | "
            f"SL={op['sl_price']} | TP={op['tp_price']} | Est SL=${op['est_sl_usd']:.2f} | Magic={op['magic']}"
        )
    print(f"MT5 Action       : {out['action_taken']} (newly_logged={out['newly_logged']})")
    if out.get("execution"):
        print(f"Execution Detail : {json.dumps(out['execution'])}")
    if out.get("closed_events"):
        print(f"Closed Events    : {json.dumps(out['closed_events'])}")


def main() -> int:
    args = parse_args()
    fixed_lot = float(args.fixed_lot) if args.fixed_lot and args.fixed_lot > 0 else None
    trader = MT5DemoTrader(strategy=args.strategy, notify=not args.no_notify)

    if args.status:
        st = trader.get_status()
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            _print_status(st)
        return 0

    if not args.loop:
        out = trader.run_once(
            fixed_lot=fixed_lot,
            risk_pct=args.risk,
            balance_override=args.balance,
            threshold_override=args.threshold,
            max_sl_usd=args.max_sl_usd,
            non_asia=args.non_asia,
            fixed_risk=args.fixed_risk,
            ignore_news=args.ignore_news,
            dry_run=args.dry_run,
        )
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            _print_run_result(out)
        return 0

    print("Starting local MT5 DEMO auto-trader loop (Ctrl+C to stop)...")
    try:
        while True:
            out = trader.run_once(
                fixed_lot=fixed_lot,
                risk_pct=args.risk,
                balance_override=args.balance,
                threshold_override=args.threshold,
                max_sl_usd=args.max_sl_usd,
                non_asia=args.non_asia,
                fixed_risk=args.fixed_risk,
                ignore_news=args.ignore_news,
                dry_run=args.dry_run,
            )
            now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            sig = out["signal"]
            print(
                f"[{now_s}] Candle={sig['candle_open_utc']} | Signal={sig['signal']} | "
                f"Action={out['action_taken']} | Equity=${out['account']['equity']:.2f}"
            )
            now_utc = datetime.now(timezone.utc)
            next_hour = now_utc.replace(minute=0, second=0, microsecond=0) + timedelta(
                hours=1, seconds=15
            )
            time.sleep(max(15.0, (next_hour - now_utc).total_seconds()))
    except KeyboardInterrupt:
        print("\nMT5 Demo auto-trader stopped by user.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
