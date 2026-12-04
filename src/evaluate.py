"""Forecast accuracy metrics, the Diebold-Mariano test and volatility-forecast losses."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def attach_actual(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Add realised value and price forecasts; origins whose future is unknown are dropped."""
    lc = np.log(df["close"])
    out = preds.copy()
    out["close0"] = df["close"].reindex(out["origin"]).values
    parts = []
    for h, g in out.groupby("horizon"):
        fut = (lc.shift(-h) - lc).reindex(g["origin"]).values
        g = g.assign(actual=fut)
        parts.append(g)
    out = pd.concat(parts).dropna(subset=["actual"])
    out["price_pred"] = out["close0"] * np.exp(out["pred"])
    out["price_actual"] = out["close0"] * np.exp(out["actual"])
    out["err"] = out["actual"] - out["pred"]
    return out


def period_filter(frame: pd.DataFrame, period: str, col: str = "origin") -> pd.DataFrame:
    v, t = pd.Timestamp(config.VAL_START), pd.Timestamp(config.TEST_START)
    if period == "validation":
        return frame[(frame[col] >= v) & (frame[col] < t)]
    if period == "test":
        return frame[frame[col] >= t]
    return frame


def dm_test(e_bench: np.ndarray, e_model: np.ndarray, h: int) -> tuple[float, float]:
    """Diebold-Mariano (squared-error loss) with Newey-West variance (lag h-1) and the Harvey et al. correction.
    Returns (mean loss differential, two-sided p-value). Positive mean => model beats the benchmark."""
    d = e_bench ** 2 - e_model ** 2
    n = len(d)
    if n < 30 or np.allclose(d, 0):
        return float(np.mean(d)) if n else float("nan"), float("nan")
    dm = d.mean()
    lag = max(h - 1, 0)
    gamma0 = np.var(d, ddof=0)
    var = gamma0
    for k in range(1, lag + 1):
        cov = np.mean((d[k:] - dm) * (d[:-k] - dm))
        var += 2 * (1 - k / (lag + 1)) * cov
    var = max(var / n, 1e-300)
    stat = dm / np.sqrt(var)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= corr
    return float(dm), float(2 * (1 - stats.t.cdf(abs(stat), n - 1)))


def forecast_metrics(frame: pd.DataFrame, benchmark: str = "naive") -> pd.DataFrame:
    rows = []
    for h, gh in frame.groupby("horizon"):
        bench = gh[gh["model"] == benchmark].set_index("origin")
        base_up = (gh.drop_duplicates("origin")["actual"] > 0).mean()
        for model, g in gh.groupby("model"):
            g = g.set_index("origin")
            b = bench.reindex(g.index)
            pe = g["price_pred"] - g["price_actual"]
            rmse, mae = np.sqrt((pe ** 2).mean()), pe.abs().mean()
            brmse = np.sqrt(((b["price_pred"] - b["price_actual"]) ** 2).mean())
            sse, sse0 = (g["err"] ** 2).sum(), (g["actual"] ** 2).sum()
            nz = g["pred"] != 0
            da = (np.sign(g.loc[nz, "pred"]) == np.sign(g.loc[nz, "actual"])).mean() if nz.any() else np.nan
            ups = int((np.sign(g.loc[nz, "pred"]) == np.sign(g.loc[nz, "actual"])).sum()) if nz.any() else 0
            maj = max(base_up, 1 - base_up)
            p_da = stats.binomtest(ups, int(nz.sum()), maj, alternative="greater").pvalue if nz.sum() > 30 else np.nan
            dm, p_dm = (np.nan, np.nan) if model == benchmark else dm_test(b["err"].values, g["err"].values, h)
            rows.append({"model": model, "horizon": h, "n": len(g), "rmse_price": rmse, "mae_price": mae,
                         "mape_pct": 100 * (pe.abs() / g["price_actual"]).mean(), "rmse_logret": np.sqrt((g["err"] ** 2).mean()),
                         "rel_rmse_vs_naive": rmse / brmse, "oos_r2_vs_zero": 1 - sse / sse0,
                         "directional_acc": da, "majority_class_rate": maj, "dir_p_vs_majority": p_da,
                         "dm_mean_loss_gain": dm, "dm_p_value": p_dm})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- volatility accuracy
def qlike(f: np.ndarray, y: np.ndarray) -> float:
    """Patton (2011) QLIKE: robust to noise in the volatility proxy; lower is better."""
    return float(np.mean(np.log(f) + y / f))


def vol_metrics(var_fc: pd.DataFrame, real: pd.DataFrame, period: str) -> pd.DataFrame:
    m = var_fc.merge(real, on=["origin", "horizon"]).dropna()
    m = period_filter(m, period)
    m = m[m["cum_var"] > 0]
    rows = []
    for (model, h), g in m.groupby(["model", "horizon"]):
        f = g["cum_var"].values / h
        for proxy, col in (("parkinson", "real_park"), ("squared_return", "real_ret2")):
            y = g[col].values / h
            rows.append({"model": model, "horizon": h, "proxy": proxy, "n": len(g), "qlike": qlike(f, y),
                         "rmse_vol_pct": 100 * np.sqrt(np.mean((np.sqrt(f * config.TRADING_DAYS) - np.sqrt(y * config.TRADING_DAYS)) ** 2)) if proxy == "parkinson" else np.nan,
                         "mean_forecast_vol_ann": float(np.sqrt(f.mean() * config.TRADING_DAYS))})
    return pd.DataFrame(rows)
