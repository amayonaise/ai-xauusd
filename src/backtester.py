"""Realistic event-driven sequential backtester with spread, slippage, swap, and weekend guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

import config


@dataclass
class BacktestResult:
    summary: dict[str, Any]
    trades_df: pd.DataFrame
    equity_curve: pd.DataFrame


def build_rule_baseline_probs(df: pd.DataFrame) -> np.ndarray:
    """Simple non-ML trend-following baseline on identical OOS bars.

    BUY when H1 EMA20 > EMA50, H4 EMA20 > EMA50, and ADX > 20.
    SELL when H1 EMA20 < EMA50, H4 EMA20 < EMA50, and ADX > 20.
    """
    n = len(df)
    probs = np.zeros((n, 3), dtype=float)
    buy_cond = (
        (df["ema20_vs_ema50_atr"] > 0.0)
        & (df["h4_ema_diff_atr"] > 0.0)
        & (df["adx_14"] > 20.0)
    )
    sell_cond = (
        (df["ema20_vs_ema50_atr"] < 0.0)
        & (df["h4_ema_diff_atr"] < 0.0)
        & (df["adx_14"] > 20.0)
    )
    probs[buy_cond.to_numpy(), 1] = 1.0
    probs[sell_cond.to_numpy(), 2] = 1.0
    neither = ~(buy_cond | sell_cond).to_numpy()
    probs[neither, 0] = 1.0
    return probs


def run_backtest(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    initial_equity: float = config.INITIAL_EQUITY,
    risk_per_trade: float = config.RISK_PER_TRADE,
    horizon: int = config.HORIZON_BARS,
    tp_mult: float = config.TP_ATR_MULT,
    sl_mult: float = config.SL_ATR_MULT,
    min_spread_usd: float = config.MIN_SPREAD_USD,
    slippage_per_side: float = config.SLIPPAGE_USD_PER_SIDE,
    point_value: float = config.POINT_VALUE,
    max_leverage: float = config.MAX_LEVERAGE,
    swap_per_oz_per_night: float = 0.0,
    close_before_weekend: bool = False,
    friday_cutoff_utc: int = config.FRIDAY_CUTOFF_UTC_HOUR,
    prob_sizing: bool = False,
    prob_sizing_min_mult: float = config.PROB_SIZING_MIN_MULT,
    prob_sizing_max_mult: float = config.PROB_SIZING_MAX_MULT,
    prob_sizing_span: float = config.PROB_SIZING_SPAN,
    be_trigger_atr: float | None = None,
) -> BacktestResult:
    """Simulate sequential single-position trading from out-of-sample probabilities."""
    n = len(df)
    if len(probs) != n:
        raise ValueError(f"Length mismatch: df={n}, probs={len(probs)}")

    ts_idx = pd.DatetimeIndex(df["time"])
    if ts_idx.tz is None:
        ts_idx = ts_idx.tz_localize("UTC")
    else:
        ts_idx = ts_idx.tz_convert("UTC")
    dows = ts_idx.day_of_week.to_numpy()
    hours = ts_idx.hour.to_numpy()
    utc_days = (ts_idx.normalize() - pd.Timestamp("1970-01-01", tz="UTC")).days.to_numpy()

    times = df["time"].to_numpy()
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    spreads = df["spread"].to_numpy(dtype=float)
    atrs = df["atr_14"].to_numpy(dtype=float)

    equity = float(initial_equity)
    trades: list[dict[str, Any]] = []
    eq_records: list[dict[str, Any]] = []

    i = 0
    while i < n - 1:
        p_buy = float(probs[i, 1])
        p_sell = float(probs[i, 2])

        direction = 0
        confidence = 0.0
        if p_buy >= threshold and p_buy > p_sell:
            direction = 1
            confidence = p_buy
        elif p_sell >= threshold and p_sell > p_buy:
            direction = -1
            confidence = p_sell

        if direction == 0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        entry_idx = i + 1
        if close_before_weekend:
            if dows[entry_idx] >= 5 or (dows[entry_idx] == 4 and hours[entry_idx] >= friday_cutoff_utc):
                eq_records.append({"time": times[i], "equity": equity})
                i += 1
                continue

        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0.0 or equity <= 0.0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        raw_entry = opens[entry_idx]
        spread_usd = max(float(spreads[entry_idx]) * point_value, min_spread_usd)
        half_cost = spread_usd / 2.0 + slippage_per_side

        sl_dist = sl_mult * atr
        tp_dist = tp_mult * atr

        if direction == 1:
            eff_entry = raw_entry + half_cost
            sl_price = raw_entry - sl_dist
            tp_price = raw_entry + tp_dist
        else:
            eff_entry = raw_entry - half_cost
            sl_price = raw_entry + sl_dist
            tp_price = raw_entry - tp_dist

        if prob_sizing:
            frac = float(np.clip((confidence - threshold) / max(prob_sizing_span, 1e-9), 0.0, 1.0))
            size_mult = prob_sizing_min_mult + frac * (prob_sizing_max_mult - prob_sizing_min_mult)
            effective_risk = risk_per_trade * size_mult
        else:
            effective_risk = risk_per_trade

        units_by_risk = (equity * effective_risk) / sl_dist
        max_units = (equity * max_leverage) / max(raw_entry, 1e-6)
        units = min(units_by_risk, max_units)
        if units <= 0.0:
            eq_records.append({"time": times[i], "equity": equity})
            i += 1
            continue

        last_idx = min(i + horizon, n - 1)
        exit_idx = last_idx
        raw_exit = closes[last_idx]
        exit_reason = "TIMEOUT"

        be_armed = False
        be_trigger_dist = (
            float(be_trigger_atr) * atr
            if (be_trigger_atr is not None and be_trigger_atr > 0.0)
            else None
        )
        be_lock_price = (
            raw_entry + 2.0 * half_cost if direction == 1 else raw_entry - 2.0 * half_cost
        )

        for j in range(entry_idx, last_idx + 1):
            if direction == 1:
                hit_sl = lows[j] <= sl_price
                hit_tp = highs[j] >= tp_price
            else:
                hit_sl = highs[j] >= sl_price
                hit_tp = lows[j] <= tp_price

            # Conservative intrabar rule: SL executes before TP if both touched in bar j.
            if hit_sl:
                exit_idx = j
                raw_exit = sl_price
                exit_reason = "BE" if be_armed else "SL"
                break
            if hit_tp:
                exit_idx = j
                raw_exit = tp_price
                exit_reason = "TP"
                break
            if close_before_weekend and dows[j] == 4 and hours[j] >= friday_cutoff_utc:
                exit_idx = j
                raw_exit = closes[j]
                exit_reason = "WEEKEND_CLOSE"
                break
            if be_trigger_dist is not None and not be_armed:
                reached_be = (
                    highs[j] >= raw_entry + be_trigger_dist
                    if direction == 1
                    else lows[j] <= raw_entry - be_trigger_dist
                )
                if reached_be:
                    be_armed = True
                    sl_price = be_lock_price

        if direction == 1:
            eff_exit = raw_exit - half_cost
            pnl_per_oz = eff_exit - eff_entry
        else:
            eff_exit = raw_exit + half_cost
            pnl_per_oz = eff_entry - eff_exit

        nights_held = max(0, int(utc_days[exit_idx] - utc_days[entry_idx]))
        swap_cost_per_oz = nights_held * swap_per_oz_per_night if swap_per_oz_per_night > 0.0 else 0.0
        pnl_per_oz_net = pnl_per_oz - swap_cost_per_oz

        swap_usd = swap_cost_per_oz * units
        pnl_usd = pnl_per_oz_net * units
        r_mult = pnl_per_oz_net / sl_dist
        equity = max(0.0, equity + pnl_usd)

        trades.append(
            {
                "signal_time": pd.Timestamp(times[i]),
                "entry_time": pd.Timestamp(times[entry_idx]),
                "exit_time": pd.Timestamp(times[exit_idx]),
                "side": "BUY" if direction == 1 else "SELL",
                "confidence": confidence,
                "risk_pct_used": round(effective_risk * 100.0, 4),
                "entry_price": eff_entry,
                "exit_price": eff_exit,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "atr_14": atr,
                "units_oz": units,
                "spread_usd": spread_usd,
                "nights_held": nights_held,
                "swap_usd": round(swap_usd, 2),
                "exit_reason": exit_reason,
                "pnl_usd": pnl_usd,
                "r_multiple": r_mult,
                "equity_after": equity,
            }
        )
        eq_records.append({"time": times[exit_idx], "equity": equity})
        i = exit_idx

    trades_df = pd.DataFrame(trades)
    equity_curve = pd.DataFrame(eq_records)
    summary = _compute_summary(
        trades_df=trades_df,
        equity_curve=equity_curve,
        initial_equity=initial_equity,
        final_equity=equity,
        threshold=threshold,
    )
    return BacktestResult(summary=summary, trades_df=trades_df, equity_curve=equity_curve)


def _compute_summary(
    trades_df: pd.DataFrame,
    equity_curve: pd.DataFrame,
    initial_equity: float,
    final_equity: float,
    threshold: float,
) -> dict[str, Any]:
    if trades_df.empty:
        return {
            "threshold": threshold,
            "total_trades": 0,
            "buy_trades": 0,
            "sell_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy_usd": 0.0,
            "expectancy_r": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_daily": 0.0,
            "total_swap_usd": 0.0,
            "final_equity": initial_equity,
            "yearly_summary": [],
        }

    pnls = trades_df["pnl_usd"].to_numpy(dtype=float)
    wins = pnls[pnls > 0.0]
    losses = pnls[pnls < 0.0]

    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(np.abs(losses.sum())) if len(losses) else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0.0 else (99.0 if gross_profit > 0 else 0.0)

    win_rate = float((pnls > 0.0).mean())
    expectancy_usd = float(pnls.mean())
    expectancy_r = float(trades_df["r_multiple"].mean())
    total_return_pct = ((final_equity / initial_equity) - 1.0) * 100.0
    total_swap_usd = float(trades_df["swap_usd"].sum()) if "swap_usd" in trades_df.columns else 0.0

    eq_series = equity_curve["equity"].astype(float)
    rolling_peak = eq_series.cummax()
    dd = (eq_series - rolling_peak) / rolling_peak.replace(0.0, np.nan)
    max_dd_pct = float(abs(dd.min()) * 100.0) if not dd.dropna().empty else 0.0

    eq_daily = equity_curve.copy()
    eq_daily["time"] = pd.to_datetime(eq_daily["time"], utc=True)
    daily_close = eq_daily.set_index("time")["equity"].resample("1D").last().ffill()
    daily_ret = daily_close.pct_change().dropna()
    if len(daily_ret) > 2 and daily_ret.std() > 1e-12:
        sharpe_daily = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252.0))
    else:
        sharpe_daily = 0.0

    trades_with_yr = trades_df.copy()
    trades_with_yr["year"] = pd.to_datetime(trades_with_yr["exit_time"], utc=True).dt.year
    yearly_summary: list[dict[str, Any]] = []
    for yr, grp in trades_with_yr.groupby("year"):
        y_pnls = grp["pnl_usd"].to_numpy(dtype=float)
        y_gp = float(y_pnls[y_pnls > 0].sum())
        y_gl = float(np.abs(y_pnls[y_pnls < 0].sum()))
        yearly_summary.append(
            {
                "year": int(yr),
                "trades": int(len(grp)),
                "win_rate": round(float((y_pnls > 0).mean()), 4),
                "profit_factor": round(y_gp / y_gl if y_gl > 0 else (99.0 if y_gp > 0 else 0.0), 3),
                "net_pnl_usd": round(float(y_pnls.sum()), 2),
            }
        )

    return {
        "threshold": round(float(threshold), 3),
        "total_trades": int(len(trades_df)),
        "buy_trades": int((trades_df["side"] == "BUY").sum()),
        "sell_trades": int((trades_df["side"] == "SELL").sum()),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(float(profit_factor), 3),
        "expectancy_usd": round(expectancy_usd, 2),
        "expectancy_r": round(expectancy_r, 4),
        "total_return_pct": round(total_return_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe_daily": round(sharpe_daily, 3),
        "total_swap_usd": round(total_swap_usd, 2),
        "final_equity": round(float(final_equity), 2),
        "yearly_summary": yearly_summary,
    }
