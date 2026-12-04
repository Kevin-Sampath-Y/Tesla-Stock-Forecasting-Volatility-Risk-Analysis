"""Volatility forecasting: historical, rolling, EWMA (RiskMetrics) and two GARCH-family models.

Output of `forecast_variance`: long table [model, origin, horizon, cum_var] where cum_var is the forecast of
the SUM of squared daily log returns over the next h trading days (decimal units, i.e. 0.0004 = 2% daily vol).
GARCH variance paths are rebuilt by hand from the fitted parameters (exactly the arch recursion) so that the
parameters are re-estimated monthly but the conditional variance is updated every day.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from src import config

warnings.filterwarnings("ignore")

SPECS = {
    "garch_n": dict(vol="GARCH", p=1, o=0, q=1, dist="normal"),   # plain GARCH(1,1), Gaussian shocks
    "gjr_t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),          # GJR-GARCH(1,1,1): leverage effect + fat tails
}


def _flat(name, df, origins, horizons, v1):
    return pd.concat([pd.DataFrame({"model": name, "origin": df.index[origins], "horizon": h,
                                    "cum_var": np.asarray(v1, float) * h}) for h in horizons])


def historical(df, origins, horizons):
    v = df["ret"].expanding(min_periods=30).var().values
    return _flat("historical", df, origins, horizons, v[origins])


def rolling21(df, origins, horizons):
    v = df["ret"].rolling(21).var().values
    return _flat("rolling21", df, origins, horizons, v[origins])


def ewma(df, origins, horizons, lam: float = 0.94):
    r = df["ret"].fillna(0.0).values
    v = np.empty(len(r))
    v[0] = r[1:31].var()
    for t in range(1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r[t] ** 2          # variance forecast for day t+1, made at t
    return _flat("ewma", df, origins, horizons, v[origins])


def garch(df, origins, horizons, kind: str, refit_every: int = config.REFIT_EVERY):
    """Walk-forward GARCH. Returns (long table of cum_var, dict with nu per origin for t-quantiles)."""
    spec = SPECS[kind]
    r = df["ret"].values
    maxh = max(horizons)
    n = len(r)
    s2 = np.full(n, np.nan)                    # conditional variance of r_t (decimal units)
    rows, nus = [], []
    for b in range(0, len(origins), refit_every):
        blk = origins[b:b + refit_every]
        i0 = blk[0]
        am = arch_model(r[1:i0 + 1] * 100, mean="Zero", **spec)
        res = am.fit(disp="off", show_warning=False)
        pr = res.params
        om, al, be = pr["omega"] / 1e4, pr["alpha[1]"], pr["beta[1]"]
        ga = pr["gamma[1]"] if "gamma[1]" in pr.index else 0.0
        nu = pr["nu"] if "nu" in pr.index else np.inf
        s2[1:i0 + 1] = (res.conditional_volatility ** 2) / 1e4
        pers = al + ga / 2 + be
        for t in blk:
            if t > i0:
                s2[t] = om + (al + ga * (r[t - 1] < 0)) * r[t - 1] ** 2 + be * s2[t - 1]
            v = om + (al + ga * (r[t] < 0)) * r[t] ** 2 + be * s2[t]      # variance of day t+1
            path = np.empty(maxh)
            path[0] = v
            for k in range(1, maxh):
                path[k] = om + pers * path[k - 1]
            cum = np.cumsum(path)
            for h in horizons:
                rows.append((kind, df.index[t], h, cum[h - 1]))
            nus.append((df.index[t], nu))
    out = pd.DataFrame(rows, columns=["model", "origin", "horizon", "cum_var"])
    return out, pd.Series(dict(nus), name="nu")


def forecast_variance(df, start_pos: int, horizons=config.HORIZONS):
    origins = np.arange(start_pos, len(df))
    parts = [historical(df, origins, horizons), rolling21(df, origins, horizons), ewma(df, origins, horizons)]
    nu = None
    for kind in SPECS:
        t, n = garch(df, origins, horizons, kind)
        parts.append(t)
        if kind == "gjr_t":
            nu = n
    return pd.concat(parts, ignore_index=True), nu


def realised_targets(df: pd.DataFrame, horizons=config.HORIZONS) -> pd.DataFrame:
    """For origin t: sum of ret^2 and of Parkinson variance over days t+1..t+h."""
    rows = []
    for h in horizons:
        fwd2 = df["ret2"][::-1].rolling(h).sum()[::-1].shift(-1)
        fwdp = df["rv_park"][::-1].rolling(h).sum()[::-1].shift(-1)
        rows.append(pd.DataFrame({"origin": df.index, "horizon": h, "real_ret2": fwd2.values, "real_park": fwdp.values}))
    return pd.concat(rows, ignore_index=True)
