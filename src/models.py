"""Forecasting models and the walk-forward engine.

Every model returns a long table  [model, origin, horizon, pred]  where `pred` is the predicted
h-day log return made at the close of day `origin`. Price forecast = close[origin] * exp(pred).

Leakage rules enforced here:
  * a model re-fitted at origin i0 only sees rows j with j + h <= i0 (the target of row j is known at i0);
  * hyper-parameters are chosen by time-series CV on data before config.VAL_START only;
  * scalers live inside the sklearn Pipeline, so they are fitted on training rows only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from src import config

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------------------ helpers
def origin_positions(df: pd.DataFrame, start: str) -> np.ndarray:
    """Integer positions of all forecast origins on/after `start` (last row included)."""
    return np.flatnonzero(df.index >= pd.Timestamp(start))


def _blocks(origins: np.ndarray, refit_every: int):
    for b in range(0, len(origins), refit_every):
        yield origins[b:b + refit_every]


def _long(name: str, df: pd.DataFrame, origins, h: int, pred) -> pd.DataFrame:
    return pd.DataFrame({"model": name, "origin": df.index[origins], "horizon": h, "pred": np.asarray(pred, float)})


# ------------------------------------------------------------------------------------ baselines
def naive(df, origins, horizons, **_):
    """Random walk: tomorrow's price = today's price (predicted log return 0). THE benchmark."""
    return pd.concat([_long("naive", df, origins, h, np.zeros(len(origins))) for h in horizons])


def drift(df, origins, horizons, **_):
    """Random walk with drift: expanding-mean daily log return times h."""
    mu = df["ret"].expanding().mean().shift(0).values
    return pd.concat([_long("drift", df, origins, h, mu[origins] * h) for h in horizons])


# ---------------------------------------------------------------------------------------- ARIMA
def select_arima_order(df: pd.DataFrame, end: str = config.VAL_START, max_pq: int = 3) -> tuple[int, int]:
    """Pick (p, q) by AIC on log returns BEFORE the validation period, with p+q >= 1.
    (ARIMA(p,1,q) on log price == ARMA(p,q) on returns.)"""
    r = df["ret"].dropna()
    r = r[r.index < pd.Timestamp(end)]
    best = (np.inf, (1, 1))
    for p in range(max_pq + 1):
        for q in range(max_pq + 1):
            if p + q == 0:        # white noise == the naive benchmark, so it is excluded on purpose
                continue
            try:
                aic = ARIMA(r.values, order=(p, 0, q), trend="n").fit().aic
            except Exception:
                continue
            if aic < best[0]:
                best = (aic, (p, q))
    return best[1]


def arima(df, origins, horizons, order=(1, 0, 1), refit_every=config.REFIT_EVERY, **_):
    """ARMA(p,q) on log returns with zero mean; params re-estimated monthly, state updated daily."""
    r = df["ret"].fillna(0.0).values
    maxh = max(horizons)
    out = {h: [] for h in horizons}
    for blk in _blocks(origins, refit_every):
        i0 = blk[0]
        res = ARIMA(r[1:i0 + 1], order=(order[0], 0, order[1]), trend="n").fit()
        last = i0
        for i in blk:
            if i > last:
                res = res.append(r[last + 1:i + 1], refit=False)
                last = i
            path = np.cumsum(res.forecast(maxh))
            for h in horizons:
                out[h].append(path[h - 1])
    return pd.concat([_long("arima", df, origins, h, out[h]) for h in horizons])


# --------------------------------------------------------------------------------------- ML models
def make_ridge(alpha=100.0):
    return Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=alpha))])


def make_xgb(max_depth=2, n_estimators=200, learning_rate=0.03, min_child_weight=20):
    return Pipeline([("sc", StandardScaler()),
                     ("m", XGBRegressor(max_depth=max_depth, n_estimators=n_estimators, learning_rate=learning_rate,
                                        min_child_weight=min_child_weight, subsample=0.8, colsample_bytree=0.8,
                                        reg_lambda=5.0, random_state=config.RANDOM_STATE, n_jobs=2, verbosity=0))])


def make_mlp(hidden=(16,), alpha=1.0):
    mlp = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3, max_iter=150,
                       random_state=config.RANDOM_STATE)
    return TransformedTargetRegressor(Pipeline([("sc", StandardScaler()), ("m", mlp)]), transformer=StandardScaler())


MAKERS = {"ridge": make_ridge, "xgboost": make_xgb, "mlp": make_mlp}
GRIDS = {
    "ridge": {"m__alpha": [1, 10, 100, 1000, 10000]},
    "xgboost": {"m__max_depth": [1, 2, 3], "m__n_estimators": [100, 300]},
    "mlp": {"regressor__m__hidden_layer_sizes": [(8,), (16, 8)], "regressor__m__alpha": [0.1, 1.0, 10.0]},
}


def tune(df, X, y, name: str, h: int, end: str = config.VAL_START, folds: int = 4) -> dict:
    """Time-series CV on rows whose target is known before `end`. Returns the best params (strings keep pipeline prefixes)."""
    ok = (df.index < pd.Timestamp(end)) & X.notna().all(axis=1) & y.notna()
    pos = np.flatnonzero(ok.values)
    pos = pos[: len(pos) - h]                                  # drop rows whose target would peek past `end`
    gs = GridSearchCV(MAKERS[name](), GRIDS[name], scoring="neg_mean_squared_error",
                      cv=TimeSeriesSplit(n_splits=folds, gap=h), n_jobs=1)
    gs.fit(X.iloc[pos].values, y.iloc[pos].values)
    return gs.best_params_


def ml_walkforward(df, X, Y, name, origins, horizons, params=None, refit_every=config.REFIT_EVERY):
    """Direct multi-horizon forecasting: one model per horizon, expanding window, refit every `refit_every` days."""
    params = params or {}
    frames = []
    valid = X.notna().all(axis=1).values
    for h in horizons:
        y = Y[f"y{h}"].values
        preds = []
        for blk in _blocks(origins, refit_every):
            i0 = blk[0]
            tr = np.flatnonzero(valid[: i0 - h + 1] & ~np.isnan(y[: i0 - h + 1]))   # rows j <= i0 - h
            m = MAKERS[name]()
            m.set_params(**params.get(h, {}))
            m.fit(X.values[tr], y[tr])
            preds.append(m.predict(np.nan_to_num(X.values[blk])))
        frames.append(_long(name, df, origins, h, np.concatenate(preds)))
    return pd.concat(frames)


def ensemble(preds: pd.DataFrame, members=("arima", "ridge", "xgboost", "mlp")) -> pd.DataFrame:
    """Equal-weight average of the member forecasts (no selection on test data, so no leakage)."""
    sub = preds[preds["model"].isin(members)]
    avg = sub.groupby(["origin", "horizon"], as_index=False)["pred"].mean()
    avg.insert(0, "model", "ensemble")
    return avg
