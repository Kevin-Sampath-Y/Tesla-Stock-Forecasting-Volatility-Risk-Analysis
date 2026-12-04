"""Exploratory analysis and the statistical tests that justify the modelling choices."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss

from src import config


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    r = df["ret"].dropna()
    return pd.DataFrame({
        "value": {
            "Observations": len(r), "Mean daily log return (%)": 100 * r.mean(),
            "Annualised return (%)": 100 * r.mean() * config.TRADING_DAYS,
            "Annualised volatility (%)": 100 * r.std() * np.sqrt(config.TRADING_DAYS),
            "Skewness": stats.skew(r), "Excess kurtosis": stats.kurtosis(r),
            "Worst day (%)": 100 * r.min(), "Best day (%)": 100 * r.max(),
            "Share of up days (%)": 100 * (r > 0).mean(),
        }})


def stationarity_and_structure(df: pd.DataFrame) -> pd.DataFrame:
    """The tests behind the project's key modelling decisions (all on data BEFORE the test period)."""
    d = df[df.index < pd.Timestamp(config.TEST_START)]
    lp, r = np.log(d["close"]).dropna(), d["ret"].dropna()
    rows = []

    def add(test, series, stat, p, reading):
        rows.append({"test": test, "series": series, "statistic": stat, "p_value": p, "reading": reading})

    s, p = adfuller(lp, autolag="AIC")[:2]
    add("ADF (H0: unit root)", "log price", s, p, "cannot reject -> non-stationary: model returns, not prices" if p > .05 else "stationary")
    s, p = adfuller(r, autolag="AIC")[:2]
    add("ADF (H0: unit root)", "log returns", s, p, "rejected -> stationary" if p < .05 else "unit root")
    s, p = kpss(lp, regression="c", nlags="auto")[:2]
    add("KPSS (H0: stationary)", "log price", s, p, "rejected -> non-stationary" if p < .05 else "stationary")
    s, p = kpss(r, regression="c", nlags="auto")[:2]
    add("KPSS (H0: stationary)", "log returns", s, p, "not rejected -> stationary" if p > .05 else "non-stationary")
    lb = acorr_ljungbox(r, lags=[10], return_df=True).iloc[0]
    add("Ljung-Box lag 10 (H0: no autocorrelation)", "returns", lb["lb_stat"], lb["lb_pvalue"],
        "little linear predictability" if lb["lb_pvalue"] > .05 else "some autocorrelation (small)")
    lb = acorr_ljungbox(r ** 2, lags=[10], return_df=True).iloc[0]
    add("Ljung-Box lag 10 (H0: none)", "squared returns", lb["lb_stat"], lb["lb_pvalue"],
        "volatility clusters -> GARCH is justified" if lb["lb_pvalue"] < .05 else "no clustering")
    lm, p = het_arch(r, nlags=10)[:2]
    add("Engle ARCH-LM lag 10 (H0: no ARCH)", "returns", lm, p, "ARCH effects present" if p < .05 else "none")
    jb, p = stats.jarque_bera(r)
    add("Jarque-Bera (H0: normal)", "returns", jb, p, "fat tails -> avoid plain normal intervals" if p < .05 else "normal")
    return pd.DataFrame(rows)
