"""A deliberately simple long/flat back-test: does forecast skill survive costs and does volatility targeting help?

Position decided at the close of day t, held over day t+1. Costs = COST_BPS per unit of turnover. No leverage, no shorting.
Cash earns 0 (risk-free ignored). This is a research illustration, NOT trading advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def stats_row(ret: pd.Series, weights: pd.Series | None = None) -> dict:
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    yrs = len(ret) / config.TRADING_DAYS
    dd = eq / eq.cummax() - 1
    vol = ret.std() * np.sqrt(config.TRADING_DAYS)
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    out = {"total_return": eq.iloc[-1] - 1, "cagr": cagr, "ann_vol": vol,
           "sharpe": ret.mean() * config.TRADING_DAYS / vol if vol > 0 else np.nan,
           "max_drawdown": dd.min(), "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan}
    if weights is not None:
        out["avg_exposure"] = float(weights.mean())
        out["turnover_per_year"] = float(weights.diff().abs().sum() / yrs)
    return out


def build_weights(df, preds, var_fc, test_start=config.TEST_START) -> dict[str, pd.Series]:
    """Weights indexed by origin date (decision date)."""
    idx = df.index[df.index >= pd.Timestamp(test_start)]
    w = {"buy_and_hold": pd.Series(1.0, index=idx)}
    p1 = preds[preds["horizon"] == 1]
    for m, g in p1.groupby("model"):
        if m == "naive":
            continue
        s = g.set_index("origin")["pred"].reindex(idx)
        w[f"{m}_signal"] = (s > 0).astype(float)
    g1 = var_fc[(var_fc["model"] == "gjr_t") & (var_fc["horizon"] == 1)].set_index("origin")["cum_var"]
    sig_ann = np.sqrt(g1 * config.TRADING_DAYS)
    target = float(sig_ann[(sig_ann.index >= pd.Timestamp(config.VAL_START)) & (sig_ann.index < pd.Timestamp(test_start))].median())
    w["vol_target"] = (target / sig_ann.reindex(idx)).clip(upper=1.0)
    w["_target_vol"] = pd.Series(target, index=idx)
    return w


def run(df, weights: dict[str, pd.Series], cost_bps: float = config.COST_BPS) -> tuple[pd.DataFrame, pd.DataFrame]:
    simple = np.exp(df["ret"]) - 1
    nxt = simple.shift(-1)
    rets = {}
    for name, w in weights.items():
        if name.startswith("_"):
            continue
        w = w.dropna()
        gross = w * nxt.reindex(w.index)
        # trading cost is charged on the day the position changes (start from flat -> pays to enter)
        turn = w.diff().abs()
        turn.iloc[0] = w.iloc[0]
        net = gross - turn * cost_bps / 1e4
        rets[name] = net
    rets = pd.DataFrame(rets).dropna()
    table = pd.DataFrame({n: stats_row(rets[n], weights[n].reindex(rets.index)) for n in rets}).T
    return rets, table


def block_bootstrap_sharpe(r: pd.Series, r_bench: pd.Series | None = None, draws: int = 2000, block: int = 21, seed: int = 42):
    """Stationary-style block bootstrap: 95% CI for the Sharpe ratio (or for the Sharpe difference vs a benchmark)."""
    rng = np.random.default_rng(seed)
    a = r.values
    b = r_bench.values if r_bench is not None else None
    n = len(a)
    nb = int(np.ceil(n / block))
    out = np.empty(draws)
    for k in range(draws):
        starts = rng.integers(0, n - block + 1, nb)
        ix = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        sa = a[ix].mean() / a[ix].std() * np.sqrt(config.TRADING_DAYS)
        if b is not None:
            sb = b[ix].mean() / b[ix].std() * np.sqrt(config.TRADING_DAYS)
            out[k] = sa - sb
        else:
            out[k] = sa
    return np.percentile(out, [2.5, 97.5])
