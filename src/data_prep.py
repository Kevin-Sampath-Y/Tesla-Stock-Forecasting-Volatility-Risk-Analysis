"""Load, validate and enrich the raw price file."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

REQUIRED = ["open", "high", "low", "close", "volume"]


def load_raw(path=config.RAW_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.download_data")
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return df[REQUIRED].astype(float)


def validate(df: pd.DataFrame) -> dict:
    """Hard checks (raise) and soft checks (reported). Returns a small data-quality summary."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("dates must be unique and sorted")
    if df[REQUIRED].isna().any().any():
        raise ValueError("NaN values in the price file")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("non-positive prices")
    bad_range = ((df["high"] < df["low"]) | (df["close"] > df["high"] * 1.0001) | (df["close"] < df["low"] * 0.9999))
    if bad_range.any():
        raise ValueError(f"{int(bad_range.sum())} rows where close is outside the high-low range")
    gaps = df.index.to_series().diff().dt.days.dropna()
    r = np.log(df["close"]).diff().dropna()
    return {
        "rows": int(len(df)),
        "start": str(df.index[0].date()),
        "end": str(df.index[-1].date()),
        "longest_gap_days": int(gaps.max()),
        "zero_volume_days": int((df["volume"] <= 0).sum()),
        "largest_daily_move": float(r.abs().max()),
        "largest_move_date": str(r.abs().idxmax().date()),
    }


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Log returns plus two daily variance proxies used as 'realised volatility' targets."""
    out = df.copy()
    out["ret"] = np.log(out["close"]).diff()
    # Parkinson (1980) range-based variance: far less noisy than the squared return.
    out["rv_park"] = (np.log(out["high"] / out["low"]) ** 2) / (4 * np.log(2))
    out["ret2"] = out["ret"] ** 2
    return out


def prepare() -> tuple[pd.DataFrame, dict]:
    raw = load_raw()
    info = validate(raw)
    return add_returns(raw), info
