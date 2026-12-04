"""Fetch daily TSLA prices into data/raw/TSLA.csv.

    python -m src.download_data                 # public CSV on GitHub (default, tested)
    python -m src.download_data --source yfinance   # refresh to today via Yahoo Finance (optional)
"""
from __future__ import annotations

import argparse
import io
import urllib.request

import pandas as pd

from src import config

COLS = ["date", "open", "high", "low", "close", "volume"]


def from_github() -> pd.DataFrame:
    with urllib.request.urlopen(config.DATA_URL, timeout=60) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    return df[COLS]


def from_yfinance() -> pd.DataFrame:
    import yfinance as yf          # optional dependency: pip install yfinance

    raw = yf.download(config.TICKER, start="2010-06-29", auto_adjust=True, progress=False)
    raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
    raw = raw.reset_index().rename(columns=str.lower).rename(columns={"price": "date"})
    return raw[COLS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["github", "yfinance"], default="github")
    args = ap.parse_args()
    df = from_yfinance() if args.source == "yfinance" else from_github()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RAW_FILE, index=False)
    print(f"saved {len(df):,} rows ({df['date'].iloc[0]} -> {df['date'].iloc[-1]}) to {config.RAW_FILE}")


if __name__ == "__main__":
    main()
