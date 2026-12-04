"""Streamlit app: explore forecasts, volatility/risk and the strategy back-test. Reads only saved artefacts (no model files)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, data_prep, evaluate, strategy  # noqa: E402

st.set_page_config(page_title="TSLA Forecasting Lab", page_icon="📈", layout="wide")

LABEL = {"naive": "Naive (random walk)", "drift": "Drift", "arima": "ARIMA", "ridge": "Ridge", "xgboost": "XGBoost",
         "mlp": "Neural net (MLP)", "ensemble": "Ensemble"}
COLOR = {"naive": "#8c8c8c", "drift": "#b9a37e", "arima": "#2a9d8f", "ridge": "#e9c46a", "xgboost": "#e76f51",
         "mlp": "#6a4c93", "ensemble": "#1d3557"}


@st.cache_data(show_spinner=False)
def load():
    df, info = data_prep.prepare()
    P = config.PROCESSED_DIR
    preds = pd.read_csv(P / "walkforward_predictions.csv", parse_dates=["origin"])
    frame = evaluate.attach_actual(preds, df)
    var_fc = pd.read_csv(P / "variance_forecasts.csv", parse_dates=["origin"])
    vt = pd.read_csv(P / "var_series.csv", parse_dates=["origin"])
    outlook = json.loads((P / "latest_outlook.json").read_text())
    weights = pd.read_csv(P / "strategy_weights.csv", index_col=0, parse_dates=True)
    card = json.loads((config.MODELS_DIR / "model_card.json").read_text())
    R = config.REPORTS_DIR
    tables = {n: pd.read_csv(R / f"{n}.csv") for n in ("forecast_metrics_test", "forecast_metrics_validation", "vol_metrics_test",
                                                       "var_backtest_test", "interval_scores_test", "stationarity_tests")}
    tables["strategy_stats"] = pd.read_csv(R / "strategy_stats.csv", index_col=0)
    return df, info, frame, var_fc, vt, outlook, weights, card, tables


def need_artifacts():
    return all((config.PROCESSED_DIR / f).exists() for f in ("walkforward_predictions.csv", "latest_outlook.json")) and \
        (config.MODELS_DIR / "model_card.json").exists()


if not need_artifacts():
    st.error("Artefacts not found. Run `python run_pipeline.py` first.")
    st.stop()

df, info, frame, var_fc, vt, outlook, weights, card, T = load()

st.sidebar.title("📈 TSLA Forecasting Lab")
page = st.sidebar.radio("Page", ["Overview", "Forecast explorer", "Model leaderboard", "Volatility & risk", "Strategy back-test", "Method & caveats"])
st.sidebar.caption(f"Data: {info['start']} to {info['end']}  \nTest period starts {config.TEST_START}  \nEducational project, not financial advice.")


def fig_layout(fig, h=420, title=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40 if title else 10, b=10), title=title, legend=dict(orientation="h", y=1.08),
                      template="plotly_white")
    return fig


# ------------------------------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Tesla (TSLA): can we forecast it?")
    st.markdown("Seven forecasting models, evaluated by **walk-forward validation** on three untouched years, plus volatility and risk models. "
                "The short answer is in the numbers below.")
    g = outlook["garch"]
    tm = T["forecast_metrics_test"]
    best = tm[(tm.horizon == 1) & (tm.model != "naive")].sort_values("rel_rmse_vs_naive").iloc[0]
    c = st.columns(4)
    c[0].metric("Last close", f"${outlook['last_close']:.2f}", help=f"As of {outlook['as_of']}")
    c[1].metric("Next-day volatility (GARCH)", f"{100 * g['daily_vol_next']:.2f}%", f"{100 * g['annualised_vol_next']:.0f}% annualised", delta_color="off", delta_arrow="off")
    c[2].metric("1-day 99% VaR", f"{outlook['var_1d_pct']['99']:.1f}%")
    c[3].metric("Best model vs naive (1-day RMSE)", f"{best.rel_rmse_vs_naive:.4f}", LABEL[best.model], delta_color="off",
                help="1.0000 = exactly as accurate as 'tomorrow = today'")
    n_sig = int(((tm.dm_p_value < 0.05) & (tm.dm_mean_loss_gain > 0)).sum())
    st.info(f"**Finding:** {n_sig} of {int((tm.model != 'naive').sum())} model/horizon combinations significantly beat the random-walk benchmark. "
            "Price direction is essentially unpredictable, but *how much* the price moves (volatility) and *how bad a bad day can be* (VaR) are forecastable.")
    fig = go.Figure(go.Scatter(x=df.index, y=df["close"], line=dict(color="#222", width=1.2), name="Close"))
    for a, b, col in ((config.VAL_START, config.TEST_START, "#e9c46a"), (config.TEST_START, str(df.index[-1].date()), "#2a9d8f")):
        fig.add_vrect(x0=a, x1=b, fillcolor=col, opacity=0.15, line_width=0)
    fig.update_yaxes(type="log", title="USD (log scale)", tickvals=[1, 2, 5, 10, 25, 50, 100, 250, 500], ticktext=["1", "2", "5", "10", "25", "50", "100", "250", "500"])
    st.plotly_chart(fig_layout(fig, 380, "Closing price. Yellow = validation, green = test."))
    st.image(str(config.FIG_DIR / "13_latest_outlook.png"), caption="Latest outlook: median = today's price, bands from GJR-GARCH volatility")

# -------------------------------------------------------------------------------- Forecast explorer
elif page == "Forecast explorer":
    st.title("Forecast explorer")
    c = st.columns(3)
    h = c[0].selectbox("Horizon (trading days)", config.HORIZONS, index=0)
    models_sel = c[1].multiselect("Models", [m for m in LABEL], default=["naive", "arima", "xgboost", "ensemble"], format_func=LABEL.get)
    period = c[2].radio("Period", ["test", "validation"], horizontal=True)
    g = evaluate.period_filter(frame[frame.horizon == h], period)
    lo, hi = g["origin"].min().date(), g["origin"].max().date()
    d0, d1 = st.slider("Date window", lo, hi, (max(lo, hi - pd.Timedelta(days=180)), hi))
    g = g[(g.origin >= pd.Timestamp(d0)) & (g.origin <= pd.Timestamp(d1))]
    pos = {d: i for i, d in enumerate(df.index)}
    g = g.assign(target_date=[df.index[pos[o] + h] for o in g["origin"]])
    fig = go.Figure()
    a = g[g.model == "naive"].set_index("target_date")["price_actual"]
    fig.add_trace(go.Scatter(x=a.index, y=a.values, name="Actual", line=dict(color="#222", width=2.5)))
    for m in models_sel:
        s = g[g.model == m].set_index("target_date")["price_pred"]
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=LABEL[m], line=dict(color=COLOR[m], width=1.4, dash="solid" if m == "ensemble" else "dot")))
    st.plotly_chart(fig_layout(fig, 430, f"{h}-day-ahead price forecast, plotted at the date being predicted"))
    mt = evaluate.forecast_metrics(g[g.model.isin(set(models_sel) | {"naive"})])
    mt = mt[mt.model.isin(models_sel)][["model", "rmse_price", "mape_pct", "rel_rmse_vs_naive", "oos_r2_vs_zero"]]
    mt["model"] = mt["model"].map(LABEL)
    st.dataframe(mt.rename(columns={"rmse_price": "RMSE ($)", "mape_pct": "MAPE (%)", "rel_rmse_vs_naive": "RMSE vs naive", "oos_r2_vs_zero": "OOS R²"}).round(4),
                 hide_index=True)
    st.caption("Notice that every model's line looks like the actual price shifted by h days: that is the signature of a forecast that cannot beat the random walk.")

# ------------------------------------------------------------------------------- Model leaderboard
elif page == "Model leaderboard":
    st.title("Model leaderboard")
    per = st.radio("Evaluation period", ["test", "validation"], horizontal=True)
    tm = T[f"forecast_metrics_{per}"]
    h = st.selectbox("Horizon", config.HORIZONS)
    g = tm[tm.horizon == h].copy()
    g["model"] = g["model"].map(LABEL)
    g["Significantly better than naive?"] = np.where((g.dm_p_value < 0.05) & (g.dm_mean_loss_gain > 0), "yes", np.where(g.model == LABEL["naive"], "benchmark", "no"))
    show = g[["model", "rmse_price", "mape_pct", "rel_rmse_vs_naive", "oos_r2_vs_zero", "directional_acc", "majority_class_rate", "dm_p_value", "Significantly better than naive?"]]
    st.dataframe(show.rename(columns={"model": "Model", "rmse_price": "RMSE ($)", "mape_pct": "MAPE (%)", "rel_rmse_vs_naive": "RMSE vs naive",
                                      "oos_r2_vs_zero": "OOS R² (log-ret)", "directional_acc": "Direction acc.", "majority_class_rate": "Always-up rate",
                                      "dm_p_value": "Diebold-Mariano p"}).round(4), hide_index=True)
    fig = go.Figure(go.Bar(x=g["model"], y=g["rel_rmse_vs_naive"], marker_color=[COLOR[k] for k in tm[tm.horizon == h]["model"]]))
    fig.add_hline(y=1, line_color="black")
    fig.update_yaxes(range=[0.98, max(1.04, g["rel_rmse_vs_naive"].max() + 0.01)], title="RMSE relative to naive")
    st.plotly_chart(fig_layout(fig, 360, "Below the black line would mean beating the random walk"))
    st.image(str(config.FIG_DIR / "07_cumulative_error_vs_naive.png"), caption="Cumulative squared-error gain over naive (test period)")

# --------------------------------------------------------------------------------- Volatility & risk
elif page == "Volatility & risk":
    st.title("Volatility & risk")
    mdl = st.multiselect("Volatility models", ["historical", "rolling21", "ewma", "garch_n", "gjr_t"], default=["ewma", "gjr_t"])
    s = var_fc[(var_fc.horizon == 1) & (var_fc.origin >= pd.Timestamp(config.TEST_START))]
    fig = go.Figure()
    real = np.sqrt(df["rv_park"].rolling(5).mean() * 252) * 100
    real = real[real.index >= pd.Timestamp(config.TEST_START)]
    fig.add_trace(go.Scatter(x=real.index, y=real, fill="tozeroy", name="Realised (5d, range-based)", line=dict(color="#cfcfcf")))
    for m in mdl:
        x = s[s.model == m].set_index("origin")["cum_var"]
        fig.add_trace(go.Scatter(x=x.index, y=100 * np.sqrt(x * 252), name=m, mode="lines"))
    fig.update_yaxes(title="annualised %")
    st.plotly_chart(fig_layout(fig, 380, "Next-day volatility forecast vs realised"))
    lvl = st.radio("VaR level", [0.95, 0.99], format_func=lambda x: f"{int(x * 100)}%", horizontal=True)
    v = vt[(vt.model == "gjr_t") & (vt.level == lvl) & (vt.origin >= pd.Timestamp(config.TEST_START))]
    hit = v[v.next_ret < -v["var"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v.origin, y=-100 * v["var"], name="VaR threshold", line=dict(color="#e63946")))
    fig.add_trace(go.Scatter(x=v.origin, y=100 * v.next_ret, mode="markers", name="Next-day return", marker=dict(size=3, color="#555")))
    fig.add_trace(go.Scatter(x=hit.origin, y=100 * hit.next_ret, mode="markers", name="Breach", marker=dict(size=8, color="#e63946", line=dict(width=1, color="black"))))
    fig.update_yaxes(title="%")
    st.plotly_chart(fig_layout(fig, 380, f"GJR-GARCH-t {int(lvl * 100)}% VaR: {len(hit)} breaches in {len(v)} days (expected {(1 - lvl) * len(v):.1f})"))
    vb = T["var_backtest_test"]
    vb = vb[vb.level == lvl][["model", "days", "violations", "expected", "kupiec_p", "christoffersen_p"]]
    st.dataframe(vb.round(3), hide_index=True)
    st.caption("Kupiec p small = wrong number of breaches. Christoffersen p small = breaches come in clusters.")

# ------------------------------------------------------------------------------ Strategy back-test
elif page == "Strategy back-test":
    st.title("Strategy back-test")
    st.markdown("Long/flat only, no leverage, decisions at the close, held the next day. **Research illustration, not trading advice.**")
    cost = st.slider("Transaction cost per trade (basis points)", 0, 50, config.COST_BPS)
    w = weights[[c for c in weights.columns]]
    rets, tab = strategy.run(df, {c: w[c] for c in w.columns}, cost_bps=cost)
    names = st.multiselect("Strategies", list(rets.columns), default=["buy_and_hold", "vol_target", "ensemble_signal"])
    fig = go.Figure()
    for n in names:
        fig.add_trace(go.Scatter(x=rets.index, y=(1 + rets[n]).cumprod(), name=n))
    fig.update_yaxes(title="Growth of $1")
    st.plotly_chart(fig_layout(fig, 400, f"Equity curves after {cost} bps costs"))
    tt = tab.loc[names, ["cagr", "ann_vol", "sharpe", "max_drawdown", "avg_exposure", "turnover_per_year"]].copy()
    for c in ("cagr", "ann_vol", "max_drawdown", "avg_exposure"):
        tt[c] = (100 * tt[c]).round(1).astype(str) + "%"
    tt["sharpe"] = tt["sharpe"].round(2)
    tt["turnover_per_year"] = tt["turnover_per_year"].round(1)
    st.dataframe(tt)
    st.caption("Slide the cost to 0 and to 30 bps: signal strategies with high turnover change a lot, buy & hold does not.")

# ------------------------------------------------------------------------------------------ Method
else:
    st.title("Method & caveats")
    st.markdown(f"""
**Protocol.** Hyper-parameters are chosen by time-series cross-validation on data before **{config.VAL_START}**. Models are then re-fitted every
**{config.REFIT_EVERY}** trading days on an expanding window and forecast 1, 5 and 21 days ahead. {config.VAL_START} to {config.TEST_START} is a validation period;
**{config.TEST_START} onwards is the untouched test period.** Training rows only include targets already known at the forecast origin.

**Models.** Naive random walk (the benchmark), drift, ARMA{tuple(card['arma_order'])} on returns, Ridge, XGBoost, a small neural net (MLP) and an equal-weight ensemble.
Features are technical and statistical indicators computed from prices up to the forecast day only.

**Volatility and risk.** Historical, rolling, EWMA, GARCH(1,1) and GJR-GARCH(1,1,1) with Student-t errors; QLIKE loss; VaR with Kupiec and Christoffersen tests;
prediction intervals scored by coverage and the Winkler score.

**Caveats.** Stock prices are close to a random walk, so a model that "beats" the benchmark in a backtest should be treated with suspicion. Data is one stock and one
regime. Transaction costs, slippage and taxes are simplified. Nothing here is investment advice.
""")
    st.subheader("Statistical tests behind the design")
    st.dataframe(T["stationarity_tests"].round(4), hide_index=True)
    st.subheader("Model card")
    st.json(card)
