"""Latest outlook, README results text."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config, models, risk, volatility


def latest_outlook(df, X, Y, members, best, order) -> dict:
    """Fit every model on ALL available data and forecast from the last close. Saved as JSON so the app needs no model files."""
    last = len(df) - 1
    close = float(df["close"].iloc[-1])
    preds = {"naive": {h: 0.0 for h in config.HORIZONS}}
    mu = float(df["ret"].mean())
    preds["drift"] = {h: mu * h for h in config.HORIZONS}
    r = df["ret"].fillna(0.0).values
    from statsmodels.tsa.arima.model import ARIMA
    res = ARIMA(r[1:], order=(order[0], 0, order[1]), trend="n").fit()
    path = np.cumsum(res.forecast(max(config.HORIZONS)))
    preds["arima"] = {h: float(path[h - 1]) for h in config.HORIZONS}
    valid = X.notna().all(axis=1).values
    for m in members:
        preds[m] = {}
        for h in config.HORIZONS:
            y = Y[f"y{h}"].values
            tr = np.flatnonzero(valid[: last - h + 1] & ~np.isnan(y[: last - h + 1]))
            mod = models.MAKERS[m]()
            mod.set_params(**best[m][h])
            mod.fit(X.values[tr], y[tr])
            preds[m][h] = float(mod.predict(np.nan_to_num(X.values[[last]]))[0])
    comp = ("arima",) + tuple(members)
    preds["ensemble"] = {h: float(np.mean([preds[m][h] for m in comp])) for h in config.HORIZONS}

    horizons = tuple(range(1, 22))
    tab, nu = volatility.garch(df, np.array([last]), horizons, "gjr_t")
    cum = tab.sort_values("horizon")["cum_var"].values
    nu_last = float(nu.iloc[-1])
    sig1 = float(np.sqrt(cum[0]))
    var = {f"{int(l * 100)}": float(-sig1 * risk.t_quantile_scaled(1 - l, nu_last)) for l in config.VAR_LEVELS}
    qs = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    fan = {str(h): {str(q): float(close * np.exp(stats.norm.ppf(q) * np.sqrt(cum[h - 1]))) for q in qs} for h in horizons}
    return {"as_of": str(df.index[-1].date()), "last_close": close,
            "pred_logret": {m: {str(h): v for h, v in d.items()} for m, d in preds.items()},
            "pred_price": {m: {str(h): close * float(np.exp(v)) for h, v in d.items()} for m, d in preds.items()},
            "garch": {"daily_vol_next": sig1, "annualised_vol_next": sig1 * np.sqrt(config.TRADING_DAYS),
                      "annualised_vol_21d_avg": float(np.sqrt(cum[20] / 21 * config.TRADING_DAYS)), "nu": nu_last},
            "var_1d_pct": {k: 100 * v for k, v in var.items()}, "fan": fan}


LABEL = {"naive": "Naive (random walk)", "drift": "Drift", "arima": "ARIMA", "ridge": "Ridge", "xgboost": "XGBoost",
         "mlp": "Neural net (MLP)", "ensemble": "Ensemble", "historical": "Historical", "rolling21": "Rolling 21d",
         "ewma": "EWMA", "garch_n": "GARCH-N", "gjr_t": "GJR-GARCH-t", "hist_sim": "Historical sim.",
         "constant": "Constant vol", "garch_normal": "GARCH normal", "garch_fhs": "GARCH FHS",
         "buy_and_hold": "Buy & hold", "vol_target": "Volatility-targeted", "arima_signal": "ARIMA signal",
         "ridge_signal": "Ridge signal", "xgboost_signal": "XGBoost signal", "mlp_signal": "MLP signal",
         "ensemble_signal": "Ensemble signal", "drift_signal": "Drift signal"}
ORDER = ["naive", "drift", "arima", "ridge", "xgboost", "mlp", "ensemble"]


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def _p(x):
    return "n/a" if x != x else ("<0.001" if x < 0.001 else f"{x:.3f}")


def build_text(info, summ, tests, out, vb, isc, tab, outlook, order, weights) -> str:
    tm, vm = out["test"], out["vol_test"]
    s = []
    n_test = int(tm[tm.horizon == 1]["n"].iloc[0])
    s.append(f"*Test period: {config.TEST_START} to {info['end']} ({n_test} daily forecast origins per model, never used for tuning). "
             f"Data: {info['rows']:,} trading days, {info['start']} to {info['end']}. "
             f"Walk-forward = expanding window, re-fitted every {config.REFIT_EVERY} trading days.*\n")

    # ---- 1. price forecasts
    best1 = tm[(tm.horizon == 1) & (tm.model != "naive")].sort_values("rel_rmse_vs_naive").iloc[0]
    nsig = int(((tm["dm_p_value"] < 0.05) & (tm["dm_mean_loss_gain"] > 0)).sum())
    s.append("### 1. Can anything beat \"tomorrow = today\"? (price forecasts)\n")
    rows = []
    for h in (1, 21):
        g = tm[tm.horizon == h].set_index("model").reindex(ORDER)
        for m, r in g.iterrows():
            rows.append({"Horizon": f"{h}d", "Model": LABEL[m], "RMSE ($)": f"{r.rmse_price:.2f}", "MAPE (%)": f"{r.mape_pct:.2f}",
                         "RMSE vs naive": f"{r.rel_rmse_vs_naive:.3f}", "OOS R² (log-return)": f"{r.oos_r2_vs_zero:+.3f}",
                         "Direction hit-rate": "n/a" if r.directional_acc != r.directional_acc else f"{100 * r.directional_acc:.1f}% (always-up: {100 * r.majority_class_rate:.1f}%)",
                         "Diebold-Mariano p": _p(r.dm_p_value)})
    s.append(md_table(pd.DataFrame(rows)))
    s.append(f"\n**Reading it:** {nsig} of {int((tm.model != 'naive').sum())} model/horizon combinations beat the naive forecast at the 5% level "
             f"(Diebold-Mariano). The best 1-day RMSE ratio is {best1.rel_rmse_vs_naive:.4f} ({LABEL[best1.model]}), i.e. a tie. "
             "This is the expected result for a liquid stock and is the main lesson of the project: the value is in measuring that honestly, "
             "not in a fake accuracy number. RMSE in dollars and R² on log-returns can disagree at 21 days because dollar errors are dominated by "
             "high-price periods; neither difference is statistically significant.\n")

    # ---- 2. volatility
    s.append("### 2. Volatility IS forecastable (next-day variance, QLIKE vs squared return, lower is better)\n")
    q = vm[(vm.proxy == "squared_return")].pivot(index="model", columns="horizon", values="qlike").reindex(["historical", "rolling21", "ewma", "garch_n", "gjr_t"])
    q2 = vm[(vm.proxy == "parkinson")].pivot(index="model", columns="horizon", values="qlike").reindex(q.index)
    rows = [{"Model": LABEL[m], "1d (sq. return)": f"{q.loc[m, 1]:.4f}", "5d (sq. return)": f"{q.loc[m, 5]:.4f}",
             "21d (sq. return)": f"{q.loc[m, 21]:.4f}", "1d (range proxy)": f"{q2.loc[m, 1]:.4f}"} for m in q.index]
    s.append(md_table(pd.DataFrame(rows)))
    bq = q[1].idxmin()
    s.append(f"\n**Reading it:** against squared returns the GARCH family wins ({LABEL[bq]} best at 1 day); against the less noisy range-based proxy EWMA "
             "edges ahead and every dynamic model beats the historical estimate (EWMA only ties it against squared returns). The range proxy ignores overnight gaps, "
             "so the two proxies disagree on the winner; I report both instead of picking one.\n")

    # ---- 3. VaR
    s.append("### 3. Value-at-Risk back-test (1-day, test period)\n")
    rows = []
    for lev in (0.95, 0.99):
        g = vb[vb.level == lev].set_index("model").reindex(["rolling21", "ewma", "garch_n", "gjr_t", "hist_sim", "historical"])
        for m, r in g.iterrows():
            ok = "pass" if r.kupiec_p > 0.05 else "FAIL"
            rows.append({"Level": f"{int(lev * 100)}%", "Model": LABEL[m], "Breaches": f"{int(r.violations)} (expected {r.expected})",
                         "Kupiec p": _p(r.kupiec_p), "Christoffersen p": _p(r.christoffersen_p), "Coverage test": ok})
    s.append(md_table(pd.DataFrame(rows)))
    g99 = vb[(vb.level == 0.99)]
    passers = [LABEL[m] for m in g99[g99.kupiec_p > 0.20]["model"]]
    s.append(f"\n**Reading it:** at 99% the models that comfortably pass the coverage test (Kupiec p above 0.20) are: {', '.join(passers)}. Models that assume normal returns breach "
             "about twice as often as promised, which is what fat tails do. GJR-GARCH with Student-t errors gets the tail right.\n")

    # ---- 4. intervals
    s.append("### 4. Prediction intervals: coverage of the realised h-day return\n")
    rows = []
    for lev in config.INTERVAL_LEVELS:
        for h in config.HORIZONS:
            g = isc[(isc.level == lev) & (isc.horizon == h)].set_index("method").reindex(["constant", "garch_normal", "garch_fhs"])
            rows.append({"Nominal": f"{int(lev * 100)}%", "Horizon": f"{h}d",
                         **{LABEL[m]: f"{100 * r.coverage:.1f}% / {r.winkler_score:.3f}" for m, r in g.iterrows()}})
    s.append(md_table(pd.DataFrame(rows)))
    s.append("\n*Cells show empirical coverage / Winkler interval score (lower is better).* Intervals are centred on today's price, because no mean forecast earned the right to move the centre.\n")

    # ---- 5. strategy
    s.append(f"### 5. Does it make money? Long/flat back-test (after {config.COST_BPS} bps costs)\n")
    rows = []
    for m, r in tab.iterrows():
        rows.append({"Strategy": LABEL.get(m, m), "CAGR": f"{100 * r.cagr:.1f}%", "Volatility": f"{100 * r.ann_vol:.1f}%", "Sharpe": f"{r.sharpe:.2f}",
                     "Sharpe 95% CI": f"[{r.sharpe_ci_low:.2f}, {r.sharpe_ci_high:.2f}]", "Max drawdown": f"{100 * r.max_drawdown:.1f}%",
                     "Trades/yr (turnover)": f"{r.turnover_per_year:.1f}"})
    s.append(md_table(pd.DataFrame(rows)))
    s.append("\n**Reading it:** no strategy has a Sharpe ratio distinguishable from buy & hold (block-bootstrap intervals overlap heavily and the difference intervals include 0). "
             "Naive sign-of-forecast trading mostly pays costs. Volatility targeting trims risk a little but does not raise the Sharpe ratio on this sample. "
             "Research illustration only, not trading advice.\n")

    # ---- 6. outlook
    o = outlook
    s.append(f"### 6. Latest outlook (as of {o['as_of']}, close ${o['last_close']:.2f})\n")
    g = o["garch"]
    s.append(f"- GJR-GARCH-t expects next-day volatility of **{100 * g['daily_vol_next']:.2f}%** ({100 * g['annualised_vol_next']:.0f}% annualised); "
             f"average over the next 21 days {100 * g['annualised_vol_21d_avg']:.0f}% annualised.")
    s.append(f"- 1-day VaR: 95% = **{o['var_1d_pct']['95']:.1f}%**, 99% = **{o['var_1d_pct']['99']:.1f}%** of the position.")
    f21 = o["fan"]["21"]
    s.append(f"- 21-day 80% range: **${f21['0.1']:.0f} to ${f21['0.9']:.0f}** around a median of ${f21['0.5']:.0f} (random-walk centre).")
    s.append(f"- Ensemble point forecast: ${o['pred_price']['ensemble']['1']:.2f} (1d), ${o['pred_price']['ensemble']['5']:.2f} (5d), ${o['pred_price']['ensemble']['21']:.2f} (21d), "
             "which the test above shows is indistinguishable from the current price.\n")
    return "\n".join(s)


START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def write(text: str) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "summary.md").write_text(text, encoding="utf-8")
    readme = config.ROOT / "README.md"
    if readme.exists():
        body = readme.read_text(encoding="utf-8")
        if START in body and END in body:
            head, rest = body.split(START, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(head + START + "\n" + text + "\n" + END + tail, encoding="utf-8")
