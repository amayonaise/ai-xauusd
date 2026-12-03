"""Champion Combination & 4-Pillar Stress-Test Verification (Strictly Causal).

Tests combinations of the Phase 4 + Multi-Seed Bagging + Causal Temperature
Scaling + Asymmetric SELL Filters across:
  - Disjoint-seed replication (SEEDS_10 vs SEEDS_20 vs ALT_SEEDS_10)
  - 4 Stress Diagnostics:
      1. Year-by-year OOS (2021-2026) on Opsi 1 Flat 1%
      2. BUY vs SELL breakdown (Tr / WR% / PF / ExpR)
      3. 2x Harsh Friction Stress Test (spread 0.40, slippage 0.20/side, swap 0.25)
      4. Monte Carlo Trade-Order Reshuffling (2,000 permutations, seed=2026) on $100

Zero production files are modified.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.backtester import BacktestResult, run_backtest
from scripts.train_phase4_bagging_calibration import (
    SEEDS_20,
    _fit_predict_lgb,
    _temperature_calibrate,
)
from scripts.train_phase4_feature_pruning import (
    _prepare_dataset,
    _summarize_bt,
    simulate_100_opsi1,
)
from scripts.train_phase4_next_experiments import _split_fold_spaced
from scripts.train_phase4_soft_pruning import _fold_r_consistency

REPORT_PATH = config.MODELS_DIR / "phase4_champion_stress_report.json"

SEEDS_10: list[int] = SEEDS_20[:10]
ALT_SEEDS_10: list[int] = [77, 177, 277, 377, 477, 577, 677, 777, 877, 977]
ALL_30_SEEDS: list[int] = SEEDS_20 + ALT_SEEDS_10

STRESS_TARGET_NAMES: list[str] = [
    "0_phase4_seed42",
    "A_bag10_temp",
    "B_bag10_temp_sD1dn",
    "D_combo_sD1dn_s54",
    "E_combo_sD1dn_s53",
    "F_raw_b51_s53_sD1dn",
    "H_alt10_temp_sD1dn",
]


def _make_probs(
    oos_sides: np.ndarray,
    p_stream: np.ndarray,
    non_asia_mask: np.ndarray | None,
    thr_buy: float = 0.52,
    thr_sell: float = 0.52,
    sell_d1_filter: np.ndarray | None = None,
) -> np.ndarray:
    sides = oos_sides.copy()
    if non_asia_mask is not None:
        sides[~non_asia_mask] = 0
    if sell_d1_filter is not None:
        sides[(sides == -1) & (~sell_d1_filter)] = 0

    p_b = p_stream if thr_buy == 0.52 else np.where(p_stream >= thr_buy, np.maximum(p_stream, 0.5201), np.minimum(p_stream, 0.5199))
    p_s = p_stream if thr_sell == 0.52 else np.where(p_stream >= thr_sell, np.maximum(p_stream, 0.5201), np.minimum(p_stream, 0.5199))

    probs = np.zeros((len(sides), 3), dtype=float)
    probs[sides == 1, 1] = p_b[sides == 1]
    probs[sides == -1, 2] = p_s[sides == -1]
    probs[sides == 0, 0] = 1.0
    return probs


def _run_native_bt(
    oos_df: pd.DataFrame,
    probs_3col: np.ndarray,
    prob_sizing: bool,
    min_spread_usd: float = config.MIN_SPREAD_USD,
    slippage_per_side: float = config.SLIPPAGE_USD_PER_SIDE,
    swap_per_oz_per_night: float = config.SWAP_USD_PER_OZ_PER_NIGHT,
) -> BacktestResult:
    return run_backtest(
        oos_df,
        probs_3col,
        threshold=0.52,
        prob_sizing=prob_sizing,
        min_spread_usd=min_spread_usd,
        slippage_per_side=slippage_per_side,
        swap_per_oz_per_night=swap_per_oz_per_night,
        close_before_weekend=config.CLOSE_BEFORE_WEEKEND,
        friday_cutoff_utc=config.FRIDAY_CUTOFF_UTC_HOUR,
    )


def _side_breakdown(trades_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for side in ("BUY", "SELL"):
        sub = trades_df[trades_df["side"] == side]
        if sub.empty:
            out[side] = {"trades": 0, "wr": 0.0, "pf": 0.0, "exp_r": 0.0}
            continue
        pnls = sub["pnl_usd"].to_numpy(dtype=float)
        rs = sub["r_multiple"].to_numpy(dtype=float)
        wins = pnls[pnls > 0].sum()
        losses = abs(pnls[pnls < 0].sum())
        pf = float(wins / losses) if losses > 0 else 99.0
        out[side] = {
            "trades": int(len(sub)),
            "wr": round(float((pnls > 0).mean() * 100.0), 1),
            "pf": round(pf, 3),
            "exp_r": round(float(rs.mean()), 3),
        }
    return out


def _yearly_breakdown(trades_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if trades_df.empty:
        return {}
    t = trades_df.copy()
    t["year"] = pd.to_datetime(t["entry_time"], utc=True).dt.year
    t["eq_before"] = t["equity_after"].astype(float) - t["pnl_usd"].astype(float)
    out: dict[str, dict[str, Any]] = {}
    for yr in range(2021, 2027):
        sub = t[t["year"] == yr]
        if sub.empty:
            out[str(yr)] = {"trades": 0, "pf": 0.0, "ret_pct": 0.0}
            continue
        pnls = sub["pnl_usd"].to_numpy(dtype=float)
        eq_b = sub["eq_before"].to_numpy(dtype=float)
        wins = pnls[pnls > 0].sum()
        losses = abs(pnls[pnls < 0].sum())
        pf = float(wins / losses) if losses > 0 else 99.0
        comp_ret = (np.prod(1.0 + pnls / np.maximum(eq_b, 1e-6)) - 1.0) * 100.0
        out[str(yr)] = {
            "trades": int(len(sub)),
            "pf": round(pf, 2),
            "ret_pct": round(float(comp_ret), 1),
        }
    return out


def _mc_reshuffle_100(
    trades_df: pd.DataFrame,
    start_year: int,
    n_perm: int = 2000,
    seed: int = 2026,
    risk_pct: float = 0.10,
    max_sl_early: float = 35.0,
    lev: float = 500.0,
) -> dict[str, Any]:
    """2,000-permutation Monte Carlo trade-order stress test on $100 Standard Opsi 1."""
    if trades_df.empty:
        return {"n_trades": 0, "mc_pct": 0.0, "median_eq": 100.0, "p05_eq": 100.0, "p95_dd": 0.0}

    sub = trades_df.copy()
    sub["entry_dt"] = pd.to_datetime(sub["entry_time"], utc=True)
    sub = sub[(sub["entry_dt"].dt.year >= start_year) & (sub["entry_dt"].dt.hour >= 7)]
    if sub.empty:
        return {"n_trades": 0, "mc_pct": 0.0, "median_eq": 100.0, "p05_eq": 100.0, "p95_dd": 0.0}

    units = sub["units_oz"].to_numpy(dtype=float)
    valid = units > 0
    pnl_1oz = sub["pnl_usd"].to_numpy(dtype=float)[valid] / units[valid]
    sl_1oz = float(config.SL_ATR_MULT) * sub["atr_14"].to_numpy(dtype=float)[valid]
    entry_px = sub["entry_price"].to_numpy(dtype=float)[valid]
    n_tr = len(pnl_1oz)

    rng = np.random.default_rng(seed)
    finals = np.empty(n_perm, dtype=float)
    max_dds = np.empty(n_perm, dtype=float)
    mcs = np.zeros(n_perm, dtype=bool)

    for p in range(n_perm):
        order = rng.permutation(n_tr)
        eq, peak, max_dd = 100.0, 100.0, 0.0
        mc = False
        for idx in order:
            sl_v = float(sl_1oz[idx])
            if eq < 200.0 and sl_v > max_sl_early:
                continue
            oz = max(1.0, float(int((eq * risk_pct) / max(sl_v, 1e-6))))
            margin = (float(entry_px[idx]) * oz) / lev
            if eq < margin * 1.05:
                mc = True
                break
            eq += float(pnl_1oz[idx]) * oz
            if eq <= margin * 0.20:
                eq = max(0.0, eq)
                dd_now = (peak - eq) / peak * 100.0
                if dd_now > max_dd:
                    max_dd = dd_now
                mc = True
                break
            if eq > peak:
                peak = eq
            dd_now = (peak - eq) / peak * 100.0
            if dd_now > max_dd:
                max_dd = dd_now
        finals[p] = eq
        max_dds[p] = max_dd
        mcs[p] = mc

    return {
        "n_trades": int(n_tr),
        "mc_pct": round(float(mcs.mean() * 100.0), 2),
        "median_eq": round(float(np.median(finals)), 2),
        "p05_eq": round(float(np.percentile(finals, 5)), 2),
        "p95_dd": round(float(np.percentile(max_dds, 95)), 1),
    }


def main() -> int:
    t_total = time.perf_counter()
    print("Loading Phase 4 dataset, primary signals, and 39 meta-features...")
    feat_df, primary_df, meta_X, meta_cols, meta_labels = _prepare_dataset()
    assert len(meta_cols) == 39

    cand_mask = (primary_df["primary_side"] != 0) & meta_labels["meta_label"].notna()
    cand_bars = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bars][meta_cols].reset_index(drop=True)
    y_cand = meta_labels["meta_label"].iloc[cand_bars].astype(int).to_numpy()
    r_cand = meta_labels["meta_r_mult"].iloc[cand_bars].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(feat_df)
    times = feat_df["time"]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    cur_start = times.iloc[0] + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    embargo_bars = config.EMBARGO_BARS

    # Buffers for 4 base probability streams across OOS folds
    base_stream_keys = ["seed42", "bag10_raw", "bag10_temp", "bag20_temp", "alt10_temp"]
    full_streams: dict[str, np.ndarray] = {k: np.zeros(n_total, dtype=float) for k in base_stream_keys}
    oos_bars_list: list[np.ndarray] = []
    fold_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    fold_idx = 0
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy())
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        fold_idx += 1
        t_first, t_last = int(fold_bars[0]), int(fold_bars[-1])
        fold_windows.append(
            (
                pd.Timestamp(times.iloc[t_first]).tz_convert("UTC"),
                pd.Timestamp(times.iloc[t_last]).tz_convert("UTC"),
            )
        )

        tr_pos, val_pos = _split_fold_spaced(cand_bars, t_first, embargo_bars)
        X_tr, y_tr, w_tr = X_cand.iloc[tr_pos], y_cand[tr_pos], weights[tr_pos]
        X_va, y_va, w_va = X_cand.iloc[val_pos], y_cand[val_pos], weights[val_pos]

        cand_pos = np.flatnonzero((cand_bars >= t_first) & (cand_bars <= t_last))
        fc_bars = cand_bars[cand_pos]
        X_te = X_cand.iloc[cand_pos]

        va_all, te_all = [], []
        for sd in ALL_30_SEEDS:
            p_va, p_te = _fit_predict_lgb(X_tr, y_tr, w_tr, X_va, y_va, w_va, X_te, {"random_state": sd})
            va_all.append(p_va)
            te_all.append(p_te)

        if len(cand_pos) > 0:
            va_arr = np.vstack(va_all)  # (30, n_va)
            te_arr = np.vstack(te_all)  # (30, n_te)

            p_b10_raw_va = va_arr[:10].mean(axis=0)
            p_b10_raw_te = te_arr[:10].mean(axis=0)
            p_b10_tmp_te, _ = _temperature_calibrate(p_b10_raw_va, y_va, p_b10_raw_te)

            p_b20_raw_va = va_arr[:20].mean(axis=0)
            p_b20_raw_te = te_arr[:20].mean(axis=0)
            p_b20_tmp_te, _ = _temperature_calibrate(p_b20_raw_va, y_va, p_b20_raw_te)

            p_alt_raw_va = va_arr[20:].mean(axis=0)
            p_alt_raw_te = te_arr[20:].mean(axis=0)
            p_alt_tmp_te, _ = _temperature_calibrate(p_alt_raw_va, y_va, p_alt_raw_te)

            full_streams["seed42"][fc_bars] = te_arr[0]
            full_streams["bag10_raw"][fc_bars] = p_b10_raw_te
            full_streams["bag10_temp"][fc_bars] = p_b10_tmp_te
            full_streams["bag20_temp"][fc_bars] = p_b20_tmp_te
            full_streams["alt10_temp"][fc_bars] = p_alt_tmp_te

        oos_bars_list.append(fold_bars)
        cur_start = cur_end

    print(f"Fitted 30 seeds x {fold_idx} folds ({30 * fold_idx} fits) in {time.perf_counter() - t_total:.1f}s.")

    cat_bars = np.concatenate(oos_bars_list)
    oos_df = feat_df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    next_hr = (oos_df["time"] + pd.Timedelta(hours=1)).dt.hour.to_numpy()
    non_asia_mask = next_hr >= 7
    sell_d1down_mask = meta_X["aligned_d1_trend"].iloc[cat_bars].to_numpy(dtype=float) > 0.0

    # Define exact combination specs
    combos: list[dict[str, Any]] = [
        {"name": "0_phase4_seed42",     "stream": "seed42",     "thr_buy": 0.52, "thr_sell": 0.52, "sD1dn": False},
        {"name": "A_bag10_temp",        "stream": "bag10_temp", "thr_buy": 0.52, "thr_sell": 0.52, "sD1dn": False},
        {"name": "B_bag10_temp_sD1dn",  "stream": "bag10_temp", "thr_buy": 0.52, "thr_sell": 0.52, "sD1dn": True},
        {"name": "C_bag10_temp_b52_s54","stream": "bag10_temp", "thr_buy": 0.52, "thr_sell": 0.54, "sD1dn": False},
        {"name": "D_combo_sD1dn_s54",   "stream": "bag10_temp", "thr_buy": 0.52, "thr_sell": 0.54, "sD1dn": True},
        {"name": "E_combo_sD1dn_s53",   "stream": "bag10_temp", "thr_buy": 0.52, "thr_sell": 0.53, "sD1dn": True},
        {"name": "F_raw_b51_s53_sD1dn", "stream": "bag10_raw",  "thr_buy": 0.51, "thr_sell": 0.53, "sD1dn": True},
        {"name": "G_bag20_temp_sD1dn",  "stream": "bag20_temp", "thr_buy": 0.52, "thr_sell": 0.52, "sD1dn": True},
        {"name": "H_alt10_temp_sD1dn",  "stream": "alt10_temp", "thr_buy": 0.52, "thr_sell": 0.52, "sD1dn": True},
        {"name": "I_alt10_temp",        "stream": "alt10_temp", "thr_buy": 0.52, "thr_sell": 0.52, "sD1dn": False},
    ]

    main_rows: list[dict[str, Any]] = []
    stress_details: dict[str, Any] = {}
    base_fold_r: list[float] | None = None

    for c in combos:
        name = c["name"]
        p_s = full_streams[c["stream"]][cat_bars]
        d1_flt = sell_d1down_mask if c["sD1dn"] else None
        probs_opsi1 = _make_probs(oos_sides, p_s, non_asia_mask, c["thr_buy"], c["thr_sell"], d1_flt)
        probs_all = _make_probs(oos_sides, p_s, None, c["thr_buy"], c["thr_sell"], d1_flt)

        bt_flat = _run_native_bt(oos_df, probs_opsi1, prob_sizing=False)
        bt_ps = _run_native_bt(oos_df, probs_opsi1, prob_sizing=True)
        bt_all52_ps = _run_native_bt(oos_df, probs_all, prob_sizing=True)
        std100 = {str(yr): simulate_100_opsi1(bt_all52_ps.trades_df, start_year=yr) for yr in (2024, 2025, 2026)}

        fold_r = _fold_r_consistency(bt_flat.trades_df, fold_windows)
        if name == "0_phase4_seed42":
            base_fold_r = fold_r

        pos_folds = sum(1 for r in fold_r if r > 0.0)
        beat_folds = sum(1 for a, b in zip(fold_r, base_fold_r) if a > b) if base_fold_r is not None else 0

        main_rows.append(
            {
                "name": name,
                "opsi1_flat": _summarize_bt(bt_flat.summary),
                "opsi1_ps": _summarize_bt(bt_ps.summary),
                "std100_opsi1": std100,
                "pos_folds": pos_folds,
                "beat_folds": beat_folds,
            }
        )

        if name in STRESS_TARGET_NAMES:
            # 3. Harsh 2x friction
            bt_harsh_flat = _run_native_bt(
                oos_df, probs_opsi1, prob_sizing=False,
                min_spread_usd=0.40, slippage_per_side=0.20, swap_per_oz_per_night=0.25,
            )
            bt_harsh_all_ps = _run_native_bt(
                oos_df, probs_all, prob_sizing=True,
                min_spread_usd=0.40, slippage_per_side=0.20, swap_per_oz_per_night=0.25,
            )
            harsh_100 = {
                "2024": simulate_100_opsi1(bt_harsh_all_ps.trades_df, start_year=2024),
                "2026": simulate_100_opsi1(bt_harsh_all_ps.trades_df, start_year=2026),
            }
            stress_details[name] = {
                "side_breakdown": _side_breakdown(bt_flat.trades_df),
                "yearly_breakdown": _yearly_breakdown(bt_flat.trades_df),
                "harsh_2x_flat": _summarize_bt(bt_harsh_flat.summary),
                "harsh_2x_100": harsh_100,
                "mc_2024": _mc_reshuffle_100(bt_all52_ps.trades_df, start_year=2024, n_perm=2000, seed=2026),
                "mc_2026": _mc_reshuffle_100(bt_all52_ps.trades_df, start_year=2026, n_perm=2000, seed=2026),
            }

    # Print formatted tables
    print("\n" + "=" * 126)
    print("CHAMPION COMBINATION & DISJOINT-SEED REPLICATION (OPSI 1 FLAT 1% + PROB-SIZED + $100 STANDARD)")
    print("=" * 126)
    h1 = (
        f"{'Variant':<21} | {'Opsi1 Flat1%: Tr  PF    Ret%   DD%   Sh  ExpR':<45} | "
        f"{'PS: Ret%  DD%':<14} | {'$100 24 / 25 / 26 (DD26)':<28} | {'Pos(Beat)'}"
    )
    print(h1)
    print("-" * len(h1))
    for r in main_rows:
        f = r["opsi1_flat"]
        ps = r["opsi1_ps"]
        s24, s25, s26 = r["std100_opsi1"]["2024"], r["std100_opsi1"]["2025"], r["std100_opsi1"]["2026"]
        print(
            f"{r['name']:<21} | "
            f"{f['trades']:>3} {f['profit_factor']:>5.3f} {f['total_return_pct']:>+6.2f}% {f['max_drawdown_pct']:>5.2f}% {f['sharpe_daily']:>+5.2f} {f['expectancy_r']:>+5.3f} | "
            f"{ps['total_return_pct']:>+6.2f}% {ps['max_drawdown_pct']:>5.2f}% | "
            f"${s24['final_eq']:>5.0f}/${s25['final_eq']:>5.0f}/${s26['final_eq']:>4.0f} ({s26['max_dd']:>4.1f}%) | "
            f"{r['pos_folds']:>2}/{fold_idx} (+{r['beat_folds']})"
        )

    print("\n" + "=" * 116)
    print("STRESS DIAGNOSTIC 1 & 2: BUY vs SELL + YEARLY OOS (2021-2026, OPSI 1 FLAT 1%)")
    print("=" * 116)
    for name in STRESS_TARGET_NAMES:
        st = stress_details[name]
        sb = st["side_breakdown"]
        yb = st["yearly_breakdown"]
        yr_str = " | ".join(f"{yr}:{yb[yr]['trades']:>2}t PF={yb[yr]['pf']:>4.2f} {yb[yr]['ret_pct']:>+5.1f}%" for yr in ("2021", "2022", "2023", "2024", "2025", "2026"))
        print(
            f"{name:<20} | B:{sb['BUY']['trades']:>3}t WR={sb['BUY']['wr']:>4.1f}% PF={sb['BUY']['pf']:>4.2f} | "
            f"S:{sb['SELL']['trades']:>2}t WR={sb['SELL']['wr']:>4.1f}% PF={sb['SELL']['pf']:>4.2f}"
        )
        print(f"    Years: {yr_str}")

    print("\n" + "=" * 124)
    print("STRESS DIAGNOSTIC 3 & 4: 2x HARSH FRICTION (Spread=0.40, Slip=0.20, Swap=0.25) + 2,000x MONTE CARLO ($100)")
    print("=" * 124)
    print(
        f"{'Variant':<20} | {'Harsh Flat1%: PF  Ret%  DD%  Sh':<33} | {'Harsh $100 24/26':<18} | "
        f"{'MC24: MC%  Med$   P05$  P95DD':<29} | {'MC26: MC%  Med$   P05$  P95DD'}"
    )
    print("-" * 124)
    for name in STRESS_TARGET_NAMES:
        st = stress_details[name]
        hf = st["harsh_2x_flat"]
        h100 = st["harsh_2x_100"]
        m24 = st["mc_2024"]
        m26 = st["mc_2026"]
        print(
            f"{name:<20} | "
            f"{hf['profit_factor']:>4.2f} {hf['total_return_pct']:>+6.1f}% {hf['max_drawdown_pct']:>5.1f}% {hf['sharpe_daily']:>+5.2f}   | "
            f"${h100['2024']['final_eq']:>5.0f} / ${h100['2026']['final_eq']:>4.0f}     | "
            f"{m24['mc_pct']:>4.1f}% ${m24['median_eq']:>6.0f} ${m24['p05_eq']:>5.0f} {m24['p95_dd']:>4.1f}% | "
            f"{m26['mc_pct']:>4.1f}% ${m26['median_eq']:>5.0f} ${m26['p05_eq']:>4.0f} {m26['p95_dd']:>4.1f}%"
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_folds": fold_idx,
        "combinations": main_rows,
        "stress_diagnostics": stress_details,
        "elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved JSON report to {REPORT_PATH} (total elapsed {report['elapsed_sec']}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
