"""Central settings: paths, dates, horizons, seeds. Change things here, not in the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
RAW_FILE = RAW_DIR / "TSLA.csv"

TICKER = "TSLA"
COMPANY = "Tesla, Inc."

# Public daily OHLCV file (split-adjusted prices). A second source is used as a fallback.
DATA_URL = "https://raw.githubusercontent.com/Sixian-Li/plain-backtest/HEAD/data/processed/daily/equities/TSLA.csv"

# ---- time-based protocol (no random splits anywhere) -------------------------------------------
VAL_START = "2021-01-01"      # hyper-parameters are chosen on data BEFORE this date
TEST_START = "2023-08-01"     # final, untouched evaluation period (last ~3 years of the file)
HORIZONS = (1, 5, 21)         # 1 day, 1 week, 1 month ahead (trading days)
REFIT_EVERY = 21              # walk-forward: re-train roughly once a month
MIN_TRAIN = 756               # at least ~3 years of history before the first forecast
TRADING_DAYS = 252
RANDOM_STATE = 42

COST_BPS = 10                 # transaction cost per unit of turnover in the strategy back-test
VAR_LEVELS = (0.95, 0.99)
INTERVAL_LEVELS = (0.80, 0.95)

PALETTE = {
    "actual": "#222222",
    "naive": "#8c8c8c",
    "drift": "#b9a37e",
    "arima": "#2a9d8f",
    "ridge": "#e9c46a",
    "xgboost": "#e76f51",
    "mlp": "#6a4c93",
    "ensemble": "#1d3557",
    "accent": "#e63946",
}
