"""Causal technical / statistical features.

Every feature in row t uses prices up to and including the close of day t, nothing later.
`tests/test_pipeline.py` proves this by changing future prices and checking that old rows do not move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c, r = df["close"], df["ret"]
    lc = np.log(c)
    X = pd.DataFrame(index=df.index)
    for k in (0, 1, 2, 4):
        X[f"ret_lag{k}"] = r.shift(k)
    for k in (5, 10, 21, 63):
        X[f"mom_{k}d"] = lc - lc.shift(k)
    for k in (5, 21, 63):
        X[f"vol_{k}d"] = r.rolling(k).std()
    X["vol_ratio_5_63"] = X["vol_5d"] / X["vol_63d"]
    X["rsi_14"] = (_rsi(c) - 50) / 50
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    X["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    X["bollinger_b"] = (c - ma20) / (2 * sd20)
    lv = np.log(df["volume"])
    X["volume_z"] = (lv - lv.rolling(63).mean()) / lv.rolling(63).std()
    X["range_today"] = np.log(df["high"] / df["low"])
    X["gap_open"] = np.log(df["open"] / c.shift(1))
    X["dist_ma200"] = lc - np.log(c.rolling(200).mean())
    X["drawdown_252"] = lc - np.log(c.rolling(252).max())
    return X.replace([np.inf, -np.inf], np.nan)


def make_targets(df: pd.DataFrame, horizons) -> pd.DataFrame:
    """y_h(t) = log(close[t+h] / close[t]); NaN where the future is not yet known."""
    lc = np.log(df["close"])
    return pd.DataFrame({f"y{h}": lc.shift(-h) - lc for h in horizons}, index=df.index)
