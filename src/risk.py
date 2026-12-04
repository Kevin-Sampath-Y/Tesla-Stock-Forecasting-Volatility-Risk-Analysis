"""Value-at-Risk, prediction intervals and their statistical back-tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config


# ----------------------------------------------------------------------------------------- VaR
def t_quantile_scaled(p: float, nu: float) -> float:
    """Quantile of a unit-variance Student-t (so that sigma*q is comparable with the normal case)."""
    if not np.isfinite(nu):
        return stats.norm.ppf(p)
    return stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu)


def var_table(df: pd.DataFrame, var_fc: pd.DataFrame, nu: pd.Series, levels=config.VAR_LEVELS) -> pd.DataFrame:
    """1-day VaR (positive = loss) for each volatility model at each level, plus historical simulation."""
    d1 = var_fc[var_fc["horizon"] == 1].copy()
    d1["sigma"] = np.sqrt(d1["cum_var"])
    ret = df["ret"]
    nxt = ret.shift(-1)
    rows = []
    for level in levels:
        for model, g in d1.groupby("model"):
            g = g.set_index("origin")
            if model == "gjr_t":
                q = np.array([t_quantile_scaled(1 - level, nu.loc[o]) for o in g.index])
            else:
                q = stats.norm.ppf(1 - level)
            rows.append(pd.DataFrame({"model": model, "level": level, "origin": g.index, "var": -(g["sigma"].values * q)}))
        hs = ret.rolling(504).quantile(1 - level)                         # historical simulation
        idx = d1["origin"].drop_duplicates()
        rows.append(pd.DataFrame({"model": "hist_sim", "level": level, "origin": idx.values, "var": -hs.reindex(idx).values}))
    out = pd.concat(rows, ignore_index=True)
    out["next_ret"] = nxt.reindex(out["origin"]).values
    return out.dropna()


def kupiec_pof(violations: int, n: int, p: float) -> float:
    """Unconditional coverage LR test: is the violation rate equal to p? Returns the p-value."""
    x = violations
    pi = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * (np.log(1 - pi) if pi < 1 else 0.0) + x * (np.log(pi) if pi > 0 else 0.0)
    return float(1 - stats.chi2.cdf(max(-2 * (ll0 - ll1), 0.0), 1))


def christoffersen_ind(hits: np.ndarray) -> float:
    """Independence test: do violations cluster? Returns the p-value."""
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    if n01 + n11 == 0 or n00 + n10 == 0:
        return float("nan")
    p01, p11 = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1)
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(pr, k, m):
        return (k * np.log(pr) if k else 0.0) + (m * np.log(1 - pr) if m else 0.0)
    ll_ind = ll(p, n01 + n11, n00 + n10)
    ll_dep = ll(p01, n01, n00) + (ll(p11, n11, n10) if (n10 + n11) else 0.0)
    return float(1 - stats.chi2.cdf(max(-2 * (ll_ind - ll_dep), 0.0), 1))


def var_backtest(vt: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    sub = vt[vt["origin"] >= pd.Timestamp(start)]
    if end:
        sub = sub[sub["origin"] < pd.Timestamp(end)]
    rows = []
    for (model, level), g in sub.groupby(["model", "level"]):
        g = g.sort_values("origin")
        hits = (g["next_ret"] < -g["var"]).values
        p = 1 - level
        rows.append({"model": model, "level": level, "days": len(g), "violations": int(hits.sum()),
                     "expected": round(p * len(g), 1), "violation_rate": hits.mean(),
                     "kupiec_p": kupiec_pof(int(hits.sum()), len(g), p),
                     "christoffersen_p": christoffersen_ind(hits)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ intervals
def interval_table(df: pd.DataFrame, var_fc: pd.DataFrame, horizons=config.HORIZONS,
                   levels=config.INTERVAL_LEVELS, window: int = 756) -> pd.DataFrame:
    """Prediction intervals for the h-day log return, centred on 0 (the random walk).

    constant  : rolling 1-year std * sqrt(h), normal
    garch_norm: GJR-GARCH cumulative std, normal quantiles
    garch_fhs : GJR-GARCH std, quantiles of PAST standardised h-day returns (filtered historical simulation)
    """
    lc = np.log(df["close"])
    gj = var_fc[var_fc["model"] == "gjr_t"].set_index(["horizon", "origin"])["cum_var"]
    sd252 = df["ret"].rolling(252).std()
    rows = []
    for h in horizons:
        y = (lc.shift(-h) - lc)
        cv = gj.xs(h, level="horizon")
        sig = np.sqrt(cv)
        z = (y.reindex(sig.index) / sig)                       # standardised realised h-day return
        for level in levels:
            a = 1 - level
            zq = stats.norm.ppf(1 - a / 2)
            lo_c = -zq * sd252.reindex(sig.index) * np.sqrt(h)
            lo_g = -zq * sig
            zs = z.values
            lo_f = np.full(len(sig), np.nan)
            hi_f = np.full(len(sig), np.nan)
            for k in range(len(sig)):
                past = zs[max(0, k - window - h): max(0, k - h + 1)]      # only targets already realised at origin k
                past = past[~np.isnan(past)]
                if len(past) >= 250:
                    lo_f[k], hi_f[k] = np.quantile(past, [a / 2, 1 - a / 2])
            for method, lo, hi in (("constant", lo_c.values, -lo_c.values), ("garch_normal", lo_g.values, -lo_g.values),
                                   ("garch_fhs", lo_f * sig.values, hi_f * sig.values)):
                rows.append(pd.DataFrame({"method": method, "horizon": h, "level": level, "origin": sig.index,
                                          "lo": lo, "hi": hi, "y": y.reindex(sig.index).values}))
    return pd.concat(rows, ignore_index=True).dropna()


def interval_scores(it: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    sub = it[it["origin"] >= pd.Timestamp(start)]
    if end:
        sub = sub[sub["origin"] < pd.Timestamp(end)]
    out = []
    for (method, h, level), g in sub.groupby(["method", "horizon", "level"]):
        a = 1 - level
        inside = (g["y"] >= g["lo"]) & (g["y"] <= g["hi"])
        score = (g["hi"] - g["lo"]) + (2 / a) * (g["lo"] - g["y"]).clip(lower=0) + (2 / a) * (g["y"] - g["hi"]).clip(lower=0)
        out.append({"method": method, "horizon": h, "level": level, "n": len(g), "coverage": inside.mean(),
                    "avg_width": (g["hi"] - g["lo"]).mean(), "winkler_score": score.mean()})
    return pd.DataFrame(out)
