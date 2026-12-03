"""CLI script to generate the latest Phase 3.5 XAUUSD H1 Pure LGBM signal."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.signal_engine import generate_latest_signal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate latest Phase 3.5 XAUUSD H1 Meta-AI signal.")
    parser.add_argument(
        "--balance",
        type=float,
        default=config.INITIAL_EQUITY,
        help="Account balance in USD for lot sizing (default: 10000).",
    )
    parser.add_argument(
        "--risk",
        type=float,
        default=config.RISK_PER_TRADE * 100.0,
        help="Base risk per trade in percent (default: 1.0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional Meta-AI P(win) threshold override.",
    )
    parser.add_argument(
        "--fixed-risk",
        action="store_true",
        help="Use fixed base risk instead of probability-scaled sizing (0.5x-1.5x).",
    )
    parser.add_argument(
        "--ignore-news",
        action="store_true",
        help="Ignore USD high-impact news blackout gating.",
    )
    parser.add_argument(
        "--offline-news",
        action="store_true",
        help="Use cached/CSV calendar only without live HTTP fetch.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON output.",
    )
    return parser.parse_args()


def print_signal_summary(res: dict) -> None:
    setup = res["setup"]
    ctx = res["context"]
    reg = res["regime"]
    news = res["news_filter"]
    wk = res["weekend_guard"]
    wif = res["what_if_probs"]

    print(f"=== XAUUSD H1 PHASE {res['phase']} PURE LGBM SIGNAL ===")
    print(f"Candle Open/Close : {res['candle_open_utc']} -> {res['candle_close_utc']}")
    print(f"Reference Price   : {res['reference_price']:.2f} (ATR14: ${res['atr_14']:.2f}, Spread: {res['spread_points']} pts)")
    print(
        f"Primary (EMA+ADX) : {res['primary_signal']} "
        f"(H1 EMA={ctx['h1_ema_diff_atr']:+.2f} ATR, H4 EMA={ctx['h4_ema_diff_atr']:+.2f} ATR, ADX={ctx['h1_adx_14']:.1f})"
    )
    print(f"Final Signal      : {res['signal']} ({res['status_reason']}, Threshold: {res['threshold']:.2f})")

    if res["meta_win_prob"] is not None:
        print(f"Meta-AI P(win)    : {res['meta_win_prob']:.3f}")
    else:
        print(f"What-If Pure LGBM : BUY={wif['BUY']:.3f} | SELL={wif['SELL']:.3f}")

    if res["signal"] != "HOLD":
        print(
            f"Trade Plan        : Entry ~{setup['entry_ref']:.2f} | SL={setup['stop_loss']:.2f} (-${setup['sl_distance_usd']:.2f}) | "
            f"TP={setup['take_profit']:.2f} (+${setup['tp_distance_usd']:.2f}) | R:R=1:{setup['rr_ratio']:.2f}"
        )
        print(
            f"Position Sizing   : {setup['suggested_lots']:.2f} lots "
            f"(Risk={setup['effective_risk_pct']:.2f}% / ${setup['risk_usd']:.2f}, Mult={setup['size_mult']:.2f}x, Max Horizon={setup['max_horizon_hours']}h)"
        )
    else:
        print(
            f"ATR Brackets Ref  : SL=${setup['sl_distance_usd']:.2f} (1.5 ATR) | "
            f"TP=${setup['tp_distance_usd']:.2f} (3.6 ATR) | R:R=1:{setup['rr_ratio']:.2f}"
        )

    wk_state = "BLOCKED" if wk["is_blocked"] else "CLEAR"
    news_state = "BLOCKED" if news["is_blocked"] else "CLEAR"
    if news["ignore_news"]:
        news_state += " (ignored)"
    print(
        f"Protections       : WeekendGuard={wk_state} ({wk['cutoff_utc']}) | "
        f"USD News={news_state} (source={news['source']}, {news['window_min']})"
    )
    if news["blocking_events"]:
        for ev in news["blocking_events"]:
            print(f"  [BLOCK] {ev['time_utc']} ({ev['delta_min']:+.0f}m): {ev['title']}")
    elif news["upcoming_events"]:
        for ev in news["upcoming_events"][:3]:
            print(f"  [NEXT]  {ev['time_utc']} (in {ev['delta_min']/60.0:.1f}h): {ev['title']}")

    print(
        f"Regime & Context  : ER24={reg['efficiency_ratio_24']:.2f}, ER72={reg['efficiency_ratio_72']:.2f}, "
        f"ATR_Z={reg['atr_zscore_100']:+.2f}, TrendAge={reg['trend_age_bars']}h | "
        f"H1 RSI={ctx['h1_rsi_14']:.1f}, D1 EMA={ctx['d1_ema_diff_atr']:+.2f} ATR, USD24h={ctx['usd_proxy_ret_24']:+.4%}"
    )

    print(f"Top Drivers ({res['explained_for']}):")
    for d in res["top_drivers"]:
        print(f"  - {d['feature']:<24}: val={d['value']:>9.5f} | SHAP={d['shap_contrib']:>+8.5f}")


def main() -> int:
    args = parse_args()
    res = generate_latest_signal(
        balance=args.balance,
        risk_pct=args.risk,
        threshold_override=args.threshold,
        ignore_news=args.ignore_news,
        offline_news=args.offline_news,
        use_prob_sizing=not args.fixed_risk,
    )

    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print_signal_summary(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
