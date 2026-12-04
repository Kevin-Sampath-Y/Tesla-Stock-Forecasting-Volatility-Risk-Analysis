"""Fast tests (no real data needed). Run: pytest -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data_prep, evaluate, features, models, risk, strategy, volatility


def make_prices(n=1500, seed=0):
    """Synthetic GARCH-like price series with OHLCV, business-day index."""
    rng = np.random.default_rng(seed)
    vol = np.empty(n); r = np.empty(n); vol[0] = 0.02
    for t in range(n):
        if t:
            vol[t] = np.sqrt(1e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * vol[t - 1] ** 2)
        r[t] = vol[t] * rng.standard_t(6) * np.sqrt(4 / 6)
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2012-01-02", periods=n)
    hi = close * np.exp(np.abs(rng.normal(0, 0.01, n))); lo = close * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    op = np.roll(close, 1); op[0] = close[0]
    return pd.DataFrame({"open": op, "high": np.maximum.reduce([hi, op, close]), "low": np.minimum.reduce([lo, op, close]),
                         "close": close, "volume": rng.integers(1_000, 5_000, n).astype(float)}, index=idx)


@pytest.fixture(scope="module")
def df():
    return data_prep.add_returns(make_prices())


# ------------------------------------------------------------------------------------------- data
def test_validate_accepts_clean_data(df):
    info = data_prep.validate(df[data_prep.REQUIRED])
    assert info["rows"] == len(df)


def test_validate_rejects_bad_data(df):
    raw = df[data_prep.REQUIRED].copy()
    bad = raw.copy(); bad.iloc[5, bad.columns.get_loc("close")] = -1
    with pytest.raises(ValueError):
        data_prep.validate(bad)
    dup = pd.concat([raw.iloc[:3], raw.iloc[:3]])
    with pytest.raises(ValueError):
        data_prep.validate(dup)
    nan = raw.copy(); nan.iloc[3, 0] = np.nan
    with pytest.raises(ValueError):
        data_prep.validate(nan)
    rng = raw.copy(); rng.iloc[4, rng.columns.get_loc("high")] = rng.iloc[4]["low"] * 0.5
    with pytest.raises(ValueError):
        data_prep.validate(rng)


# --------------------------------------------------------------------------------------- leakage
def test_features_are_causal(df):
    """Changing FUTURE prices must not change any feature computed for earlier days."""
    cut = 1000
    base = features.build_features(df)
    alt = df.copy()
    alt.iloc[cut + 1:, alt.columns.get_loc("close")] *= 3.0
    alt.iloc[cut + 1:, alt.columns.get_loc("high")] *= 3.0
    alt.iloc[cut + 1:, alt.columns.get_loc("low")] *= 3.0
    alt.iloc[cut + 1:, alt.columns.get_loc("open")] *= 3.0
    alt.iloc[cut + 1:, alt.columns.get_loc("volume")] *= 9.0
    alt = data_prep.add_returns(alt[data_prep.REQUIRED])
    new = features.build_features(alt)
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], new.iloc[:cut + 1])


def test_targets_look_forward_exactly_h_days(df):
    Y = features.make_targets(df, (1, 5))
    assert Y["y5"].iloc[10] == pytest.approx(np.log(df["close"].iloc[15] / df["close"].iloc[10]))
    assert Y["y1"].iloc[-1] != Y["y1"].iloc[-1]          # last target unknown -> NaN


def test_ml_training_rows_never_peek(df, monkeypatch):
    """At each refit the training rows must satisfy j + h <= origin."""
    X, Y = features.build_features(df), features.make_targets(df, (5,))
    seen = []

    class Spy:
        def set_params(self, **k): return self
        def fit(self, Xtr, ytr):
            seen.append(len(ytr)); return self
        def predict(self, Xp): return np.zeros(len(Xp))
    monkeypatch.setitem(models.MAKERS, "ridge", lambda: Spy())
    origins = np.arange(1000, 1042)
    models.ml_walkforward(df, X, Y, "ridge", origins, (5,), refit_every=21)
    valid = X.notna().all(axis=1).values & ~np.isnan(Y["y5"].values)
    for i0, n_rows in zip((1000, 1021), seen):
        assert n_rows == int(valid[: i0 - 5 + 1].sum())


# ----------------------------------------------------------------------------------------- models
def test_naive_and_drift_shapes(df):
    o = models.origin_positions(df, "2016-01-01")
    n = models.naive(df, o, (1, 5)); d = models.drift(df, o, (1, 5))
    assert len(n) == len(o) * 2 and (n["pred"] == 0).all()
    assert d["pred"].notna().all()


def test_arima_runs_and_is_finite(df):
    o = models.origin_positions(df, "2016-01-01")[:45]
    p = models.arima(df, o, (1, 5, 21), order=(1, 0, 1))
    assert len(p) == len(o) * 3 and np.isfinite(p["pred"]).all()


def test_ensemble_is_mean_of_members():
    p = pd.DataFrame({"model": ["arima", "ridge"] * 2, "origin": pd.to_datetime(["2020-01-01"] * 2 + ["2020-01-02"] * 2),
                      "horizon": 1, "pred": [0.01, 0.03, -0.02, 0.0]})
    e = models.ensemble(p, members=("arima", "ridge"))
    assert e["pred"].tolist() == pytest.approx([0.02, -0.01])


# ------------------------------------------------------------------------------------- evaluation
def test_attach_actual_and_metrics_basic(df):
    o = models.origin_positions(df, "2016-01-01")
    preds = pd.concat([models.naive(df, o, (1,)), models.drift(df, o, (1,))])
    f = evaluate.attach_actual(preds, df)
    assert f["actual"].notna().all() and len(f[f.model == "naive"]) == len(o) - 1   # last origin has no outcome
    m = evaluate.forecast_metrics(f).set_index("model")
    assert m.loc["naive", "rel_rmse_vs_naive"] == pytest.approx(1.0)
    assert m.loc["naive", "oos_r2_vs_zero"] == pytest.approx(0.0)


def test_dm_detects_a_clearly_better_forecast():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 800)
    good = y + rng.normal(0, 0.2, 800)             # model error 0.2
    e_bench, e_model = y - 0 * y, y - good         # benchmark predicts 0
    gain, p = evaluate.dm_test(e_bench, e_model, h=1)
    assert gain > 0 and p < 0.001
    gain, p = evaluate.dm_test(e_bench, e_bench.copy(), h=1)
    assert p != p or p > 0.5                       # identical forecasts: no evidence


def test_qlike_is_minimised_at_the_truth():
    y = np.full(500, 0.04)
    assert evaluate.qlike(np.full(500, 0.04), y) < evaluate.qlike(np.full(500, 0.02), y)
    assert evaluate.qlike(np.full(500, 0.04), y) < evaluate.qlike(np.full(500, 0.08), y)


# ------------------------------------------------------------------------------------- volatility
def test_garch_variance_positive_and_monotone_cumulative(df):
    o = np.arange(800, 842)
    tab, nu = volatility.garch(df, o, (1, 5, 21), "gjr_t")
    assert (tab["cum_var"] > 0).all()
    one = tab[tab.origin == df.index[o[0]]].sort_values("horizon")["cum_var"].values
    assert one[0] < one[1] < one[2]
    assert (nu > 2).all()


def test_ewma_matches_recursion(df):
    o = np.array([100, 101])
    t = volatility.ewma(df, o, (1,))
    r = df["ret"].fillna(0).values
    v = r[1:31].var()
    for k in range(1, 102):
        v = 0.94 * v + 0.06 * r[k] ** 2
    assert t["cum_var"].iloc[1] == pytest.approx(v)


# ----------------------------------------------------------------------------------------- risk
def test_kupiec_known_values():
    assert risk.kupiec_pof(5, 250, 0.01) == pytest.approx(0.16185, abs=1e-4)
    assert risk.kupiec_pof(2, 200, 0.01) > 0.5
    assert risk.kupiec_pof(0, 250, 0.05) < 1e-3              # zero breaches is also wrong


def test_christoffersen_flags_clustering():
    clustered = np.array(([0] * 40 + [1] * 5) * 10)
    random_like = np.random.default_rng(0).random(450) < 0.1
    assert risk.christoffersen_ind(clustered) < 0.01
    assert risk.christoffersen_ind(random_like) > 0.05


def test_student_t_quantile_is_scaled_to_unit_variance():
    assert risk.t_quantile_scaled(0.01, np.inf) == pytest.approx(-2.3263, abs=1e-3)
    assert risk.t_quantile_scaled(0.01, 5) == pytest.approx(-2.6065, abs=1e-3)   # fatter tail than the normal's -2.326


# --------------------------------------------------------------------------------------- strategy
def test_strategy_costs_reduce_returns(df):
    idx = df.index[1000:1200]
    w = {"flipper": pd.Series(np.tile([0.0, 1.0], 100), index=idx), "buy_and_hold": pd.Series(1.0, index=idx)}
    r0, _ = strategy.run(df, w, cost_bps=0)
    r1, _ = strategy.run(df, w, cost_bps=25)
    assert (r1["flipper"].sum() < r0["flipper"].sum()) and r1["buy_and_hold"].sum() < r0["buy_and_hold"].sum()
    assert r1["buy_and_hold"].iloc[1:].equals(r0["buy_and_hold"].iloc[1:])      # buy & hold pays only on day one


def test_stats_row_known_series():
    r = pd.Series([0.01] * 252)
    s = strategy.stats_row(r)
    assert s["total_return"] == pytest.approx(1.01 ** 252 - 1) and s["max_drawdown"] == 0
