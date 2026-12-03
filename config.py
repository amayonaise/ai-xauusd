"""Central configuration for the XAUUSD Intraday H1 AI signal pipeline."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent
if load_dotenv is not None:
    load_dotenv(ROOT_DIR / ".env")

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
MODELS_DIR = ROOT_DIR / "models"

# Data provider & authentication settings (configured via environment or .env)
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()
DATA_PROVIDER = os.getenv(
    "DATA_PROVIDER",
    "twelvedata" if TWELVEDATA_API_KEY else "mt5",
).strip().lower()
TWELVEDATA_CACHE_DIR = ROOT_DIR / "data" / "cache" / "twelvedata"
TWELVEDATA_DEFAULT_SPREAD_PTS = 20

DASHBOARD_USER = os.getenv("DASHBOARD_USER", "").strip()
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "").strip()

PRIMARY_SYMBOL = "XAUUSD"
PRIMARY_TIMEFRAMES: dict[str, int] = {
    "H1": 50_000,
    "H4": 25_000,
    "D1": 5_000,
}

# Verified to have 50,000 H1 bars from 2018-2026 on MetaQuotes-Demo.
INTERMARKET_SYMBOLS: tuple[str, ...] = ("XAGUSD", "EURUSD", "USDJPY", "US500")
INTERMARKET_H1_BARS = 50_000

# Trade geometry (validated for H1 swing-intraday XAUUSD).
HORIZON_BARS = 48
TP_ATR_MULT = 3.6
SL_ATR_MULT = 1.5
ATR_PERIOD = 14

# Phase 2 Primary Strategy & Meta-Labeling configuration.
PRIMARY_DONCHIAN_WINDOW = 24
ACTIVE_SESSION_START_UTC = 7
ACTIVE_SESSION_END_UTC = 18

# Event-driven backtest friction & sizing parameters.
INITIAL_EQUITY = 10_000.0
RISK_PER_TRADE = 0.01
MIN_SPREAD_USD = 0.20
SLIPPAGE_USD_PER_SIDE = 0.10
POINT_VALUE = 0.01
MAX_LEVERAGE = 20.0
CONTRACT_SIZE_OZ = 100.0

# Phase 3.5: Overnight Swap, Pre-Weekend Protection, & Probability-Scaled Sizing.
SWAP_USD_PER_OZ_PER_NIGHT = 0.15
CLOSE_BEFORE_WEEKEND = True
FRIDAY_CUTOFF_UTC_HOUR = 20
PROB_SIZING_MIN_MULT = 0.5
PROB_SIZING_MAX_MULT = 1.5
PROB_SIZING_SPAN = 0.12

# Walk-forward expanding window validation parameters.
INITIAL_TRAIN_DAYS = 1095  # ~3 years
TEST_FOLD_DAYS = 180       # ~6 months
VAL_FRACTION = 0.10
EMBARGO_BARS = HORIZON_BARS + 2

THRESHOLD_CANDIDATES: list[float] = [0.42, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.60]
META_THRESHOLD_CANDIDATES: list[float] = [0.28, 0.31, 0.34, 0.37, 0.40, 0.43, 0.46, 0.50]
MIN_OOS_TRADES_FOR_SELECTION = 150

META_MODEL_PATH = MODELS_DIR / "meta_lgbm_xauusd_h1.joblib"
META_REPORT_PATH = MODELS_DIR / "meta_walkforward_report.json"
META_TRADES_PATH = MODELS_DIR / "meta_oos_trades.csv"

# Phase 3: EMA + ADX Primary + De-Overlapped Ensemble Meta-Labeling + News + Paper Trader.
PHASE3_ADX_MIN = 20.0
PHASE3_TRAIN_CANDIDATE_STEP = 6
PHASE3_THRESHOLD_CANDIDATES: list[float] = [0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45]

PHASE3_MODEL_PATH = MODELS_DIR / "phase3_meta_xauusd_h1.joblib"
PHASE3_REPORT_PATH = MODELS_DIR / "phase3_walkforward_report.json"
PHASE3_TRADES_PATH = MODELS_DIR / "phase3_oos_trades.csv"

# Phase 3.5: Pure LightGBM Meta-AI artifacts.
PHASE35_THRESHOLD_CANDIDATES: list[float] = [0.24, 0.27, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.43, 0.46]
PHASE35_MODEL_PATH = MODELS_DIR / "phase35_lgbm_xauusd_h1.joblib"
PHASE35_REPORT_PATH = MODELS_DIR / "phase35_walkforward_report.json"
PHASE35_TRADES_PATH = MODELS_DIR / "phase35_oos_trades.csv"

NEWS_FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NEWS_CACHE_PATH = ROOT_DIR / "data" / "cache" / "ff_calendar.json"
NEWS_MANUAL_CSV_PATH = ROOT_DIR / "data" / "economic_calendar.csv"
NEWS_CACHE_TTL_HOURS = 4
NEWS_BLACKOUT_BEFORE_MIN = 60
NEWS_BLACKOUT_AFTER_MIN = 60

PAPER_DB_PATH = ROOT_DIR / "data" / "paper_trades.db"

CLASS_NAMES: dict[int, str] = {
    0: "HOLD",
    1: "BUY",
    2: "SELL",
}

# Mean-Reversion H1 (Sideways Regime ADX <= 20) Meta-AI configuration.
MR_ADX_MAX = 20.0
MR_BB_WINDOW = 20
MR_ZSCORE_MIN = 1.5
MR_RSI_LOW = 42.0
MR_RSI_HIGH = 58.0
MR_HORIZON_BARS = 18
MR_TP_ATR_MULT = 1.6
MR_SL_ATR_MULT = 1.5
MR_EMBARGO_BARS = MR_HORIZON_BARS + 2
MR_TRAIN_CANDIDATE_STEP = 4
MR_THRESHOLD_CANDIDATES: list[float] = [0.42, 0.45, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.63]
MR_MODEL_PATH = MODELS_DIR / "mr_lgbm_xauusd_h1.joblib"
MR_REPORT_PATH = MODELS_DIR / "mr_walkforward_report.json"
MR_TRADES_PATH = MODELS_DIR / "mr_oos_trades.csv"

# London / NY Session Breakout H1 Meta-AI configuration.
SB_ASIA_START_UTC = 0
SB_ASIA_END_UTC = 6
SB_BREAKOUT_START_UTC = 7
SB_BREAKOUT_END_UTC = 16
SB_MIN_ASIA_BARS = 3
SB_HORIZON_BARS = 12
SB_TP_ATR_MULT = 2.4
SB_SL_ATR_MULT = 1.2
SB_EMBARGO_BARS = SB_HORIZON_BARS + 2
SB_TRAIN_CANDIDATE_STEP = 2
SB_THRESHOLD_CANDIDATES: list[float] = [0.28, 0.31, 0.34, 0.37, 0.40, 0.43, 0.46, 0.49, 0.52, 0.55]
SB_MODEL_PATH = MODELS_DIR / "sb_lgbm_xauusd_h1.joblib"
SB_REPORT_PATH = MODELS_DIR / "sb_walkforward_report.json"
SB_TRADES_PATH = MODELS_DIR / "sb_oos_trades.csv"

# Trend-Pullback H1 (Buy on Dip / Sell on Rally aligned with D1 + H4) Meta-AI configuration.
PB_RSI_BUY_MAX = 48.0
PB_RSI_SELL_MIN = 52.0
PB_HORIZON_BARS = 48
PB_TP_ATR_MULT = 3.2
PB_SL_ATR_MULT = 1.5
PB_EMBARGO_BARS = PB_HORIZON_BARS + 2
PB_TRAIN_CANDIDATE_STEP = 6
PB_THRESHOLD_CANDIDATES: list[float] = [0.28, 0.31, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.47, 0.50]
PB_MODEL_PATH = MODELS_DIR / "pb_lgbm_xauusd_h1.joblib"
PB_REPORT_PATH = MODELS_DIR / "pb_walkforward_report.json"
PB_TRADES_PATH = MODELS_DIR / "pb_oos_trades.csv"

# Phase 4: R-Weighted Pure LightGBM Meta-AI (thr=0.50).
PHASE4_THRESHOLD_CANDIDATES: list[float] = [0.38, 0.42, 0.45, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58]
PHASE4_SELECTED_THRESHOLD = 0.50
PHASE4_R_WEIGHT_MIN = 0.25
PHASE4_R_WEIGHT_MAX = 3.0
PHASE4_MODEL_PATH = MODELS_DIR / "phase4_rweighted_lgbm_xauusd_h1.joblib"
PHASE4_REPORT_PATH = MODELS_DIR / "phase4_walkforward_report.json"
PHASE4_TRADES_PATH = MODELS_DIR / "phase4_oos_trades.csv"
DEFAULT_LIVE_STRATEGY = "phase4"
PHASE4_SNIPER_THRESHOLD = 0.52
PHASE4_SNIPER_NON_ASIA_START_UTC = 7
PHASE4_SNIPER_MAX_SL_USD_REF = 35.0
PHASE4_SNIPER_SELL_D1_DOWN_ONLY = True
PAPER_TRADER_DEFAULT_STRATEGY = "phase4_sniper"

# Phase 4.2: Champion Bag10 + Causal Temperature Scaling + Sniper (Non-Asia + SELL D1-Down).
PHASE42_SEEDS: list[int] = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
PHASE42_TEMP_BOUNDS: tuple[float, float] = (0.25, 4.0)
PHASE42_MODEL_PATH = MODELS_DIR / "phase42_bag10_temp_xauusd_h1.joblib"
PHASE42_REPORT_PATH = MODELS_DIR / "phase42_walkforward_report.json"
PHASE42_TRADES_PATH = MODELS_DIR / "phase42_sniper_oos_trades.csv"

# Gmail SMTP notification settings (loaded from .env / environment).
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
SMTP_USER = os.getenv("SMTP_USER", "").strip()
SMTP_APP_PASSWORD = os.getenv("SMTP_APP_PASSWORD", "").replace(" ", "").strip()
NOTIFY_EMAIL_TO = os.getenv("NOTIFY_EMAIL_TO", "").strip()
DASHBOARD_PUBLIC_URL = os.getenv("DASHBOARD_PUBLIC_URL", "http://169.40.151.27:8000").strip()

# Lapis 1: Auto Model Health Monitor & Drift Alert thresholds.
HEALTH_ROLLING_WINDOW_TRADES = 25
HEALTH_WARN_LOSS_STREAK = 5
HEALTH_CRITICAL_LOSS_STREAK = 6
HEALTH_MIN_ROLLING_PF = 0.90
HEALTH_MIN_ROLLING_WR = 0.28
HEALTH_WARN_DRAWDOWN_PCT = 10.0
HEALTH_CRITICAL_DRAWDOWN_PCT = 15.0
HEALTH_BASELINE_ATR_USD = 22.0
HEALTH_ATR_DRIFT_WARN_MULT = 2.0
HEALTH_MODEL_RETRAIN_DAYS = 180

# Local MetaTrader 5 Demo Auto-Trader settings (hard-locked to DEMO accounts only).
MT5_DEMO_DB_PATH = ROOT_DIR / "data" / "mt5_demo_orders.db"
MT5_DEMO_MAGIC = 40402026
MT5_DEMO_DEVIATION_PTS = 30
