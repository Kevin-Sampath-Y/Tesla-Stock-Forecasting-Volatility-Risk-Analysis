"""All figures. Every chart answers one question and says so in its title."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf

from src import config

C = config.PALETTE
ORDER = ["naive", "drift", "arima", "ridge", "xgboost", "mlp", "ensemble"]
LABEL = {"naive": "Naive (random walk)", "drift": "Drift", "arima": "ARIMA", "ridge": "Ridge", "xgboost": "XGBoost",
         "mlp": "Neural net (MLP)", "ensemble": "Ensemble",
         "historical": "Historical", "rolling21": "Rolling 21d", "ewma": "EWMA", "garch_n": "GARCH-N", "gjr_t": "GJR-GARCH-t",
         "hist_sim": "Historical sim.", "constant": "Constant vol", "garch_normal": "GARCH normal", "garch_fhs": "GARCH FHS"}
VOLC = {"historical": "#b9a37e", "rolling21": "#8c8c8c", "ewma": "#e9c46a", "garch_n": "#2a9d8f", "gjr_t": "#1d3557", "hist_sim": "#6a4c93"}


def style():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11.5,
                         "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "legend.frameon": False,
                         "axes.titlelocation": "left"})


def save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _shade(ax, df):
    v, t = pd.Timestamp(config.VAL_START), pd.Timestamp(config.TEST_START)
    ax.axvspan(v, t, color="#e9c46a", alpha=0.18, lw=0)
    ax.axvspan(t, df.index[-1], color="#2a9d8f", alpha=0.15, lw=0)


def fig_price(df):
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a.plot(df.index, df["close"], color=C["actual"], lw=1.1)
    a.set_yscale("log")
    a.set_ylim(1.5, 700); a.set_yticks([2, 5, 10, 25, 50, 100, 250, 500]); a.set_yticklabels(["2", "5", "10", "25", "50", "100", "250", "500"])
    _shade(a, df)
    a.text(pd.Timestamp("2011-06-01"), 2.2, "Train + hyper-parameter tuning", color="#555")
    a.text(pd.Timestamp(config.VAL_START) + pd.Timedelta(days=30), 2.2, "Validation", color="#9a7b1c")
    a.text(pd.Timestamp(config.TEST_START) + pd.Timedelta(days=20), 2.2, "Test", color="#1b6f66")
    a.set_title("TSLA closing price (split-adjusted, log scale) and the time-based protocol"); a.set_ylabel("USD")
    b.bar(df.index, df["volume"] / 1e6, color="#8c8c8c", width=2); b.set_ylabel("Volume (M)")
    save(fig, "01_price_history.png")


def fig_returns(df):
    r = df["ret"].dropna()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax[0].plot(r.index, 100 * r, color=C["actual"], lw=0.5)
    ax[0].set_title("Daily log returns (%)"); ax[0].set_ylabel("%")
    ax[1].hist(100 * r, bins=90, density=True, color="#a8dadc", edgecolor="white", lw=0.3)
    x = np.linspace(-15, 15, 600)
    ax[1].plot(x, stats.norm.pdf(x, 100 * r.mean(), 100 * r.std()), color=C["accent"], lw=1.4, label="Normal")
    nu, loc, sc = stats.t.fit(100 * r)
    ax[1].plot(x, stats.t.pdf(x, nu, loc, sc), color=C["ensemble"], lw=1.4, label=f"Student-t (ν={nu:.1f})")
    ax[1].set_xlim(-15, 15); ax[1].set_title("Fat tails: t beats normal"); ax[1].legend()
    (osm, osr), (slope, icpt, _) = stats.probplot(r, dist="norm")
    ax[2].scatter(osm, osr, s=3, color=C["actual"]); ax[2].plot(osm, slope * np.asarray(osm) + icpt, color=C["accent"], lw=1.2)
    ax[2].set_title("Normal Q-Q plot"); ax[2].set_xlabel("Theoretical quantile"); ax[2].set_ylabel("Sample")
    save(fig, "02_returns_distribution.png")


def fig_vol_clustering(df):
    r = df["ret"].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.7), gridspec_kw={"width_ratios": [1.7, 1]})
    vol = r.rolling(21).std() * np.sqrt(config.TRADING_DAYS) * 100
    ax[0].plot(vol.index, vol, color=C["ensemble"], lw=1)
    ax[0].set_title("Volatility clusters: rolling 21-day volatility (annualised %)"); ax[0].set_ylabel("%")
    lags = np.arange(1, 41)
    a1, a2 = acf(r, nlags=40)[1:], acf(r ** 2, nlags=40)[1:]
    ax[1].bar(lags - 0.2, a1, width=0.4, color="#8c8c8c", label="Returns")
    ax[1].bar(lags + 0.2, a2, width=0.4, color=C["accent"], label="Squared returns")
    band = 1.96 / np.sqrt(len(r))
    ax[1].axhline(band, color="k", lw=0.7, ls="--"); ax[1].axhline(-band, color="k", lw=0.7, ls="--")
    ax[1].set_title("Direction is unpredictable, size is not"); ax[1].set_xlabel("Lag (days)"); ax[1].legend()
    save(fig, "03_volatility_clustering.png")


def fig_drawdown(df):
    dd = df["close"] / df["close"].cummax() - 1
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(dd.index, 100 * dd, 0, color=C["accent"], alpha=0.5, lw=0)
    ax.set_title(f"Drawdown from the previous peak (worst: {100 * dd.min():.0f}%)"); ax.set_ylabel("%")
    save(fig, "04_drawdown.png")


def fig_forecast_vs_actual(df, frame):
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 8.2))
    fig.subplots_adjust(hspace=0.45)
    test = frame[frame["origin"] >= pd.Timestamp(config.TEST_START)]
    pos = {d: i for i, d in enumerate(df.index)}
    for k, h in enumerate((1, 21)):
        g = test[test["horizon"] == h].copy()
        g["target_date"] = [df.index[pos[o] + h] for o in g["origin"]]
        if h == 1:
            g = g[g["origin"] >= g["origin"].max() - pd.Timedelta(days=130)]
        a = g[g["model"] == "naive"].set_index("target_date")["price_actual"]
        ax[k].plot(a.index, a.values, color=C["actual"], lw=1.8, label="Actual price")
        for m in ("naive", "arima", "xgboost", "ensemble"):
            s = g[g["model"] == m].set_index("target_date")["price_pred"]
            ax[k].plot(s.index, s.values, color=C[m], lw=1.1, ls="--" if m != "ensemble" else "-", label=LABEL[m])
        ax[k].set_title(f"{h}-day-ahead forecasts vs what actually happened" + (" (last ~6 months of test)" if h == 1 else " (whole test period)"))
        ax[k].set_ylabel("USD"); ax[k].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax[k].xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax[k].xaxis.get_major_locator()))
    save(fig, "05_forecast_vs_actual.png")


def fig_model_comparison(tm):
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for a, h in zip(ax, config.HORIZONS):
        g = tm[tm["horizon"] == h].set_index("model").reindex(ORDER)
        cols = [C[m] for m in g.index]
        bars = a.bar([LABEL[m].split(" (")[0] for m in g.index], g["rel_rmse_vs_naive"], color=cols)
        a.axhline(1, color="k", lw=1)
        a.set_ylim(0.99, 1.05); a.set_title(f"{h}-day horizon"); a.tick_params(axis="x", rotation=60)
        for b_, (m, p) in zip(bars, g["dm_p_value"].items()):
            if p == p and p < 0.05:
                a.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 0.002, "*", ha="center", fontsize=14)
    ax[0].set_ylabel("RMSE relative to naive (1.00 = tie)")
    fig.suptitle("Test period: no model beats the random walk (bars above 1.00 are worse; * = significant at 5%)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "06_model_comparison.png")


def fig_cumulative_error(frame):
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    test = frame[frame["origin"] >= pd.Timestamp(config.TEST_START)]
    for a, h in zip(ax, config.HORIZONS):
        g = test[test["horizon"] == h]
        base = g[g["model"] == "naive"].set_index("origin")["err"]
        for m in ("arima", "ridge", "xgboost", "mlp", "ensemble"):
            e = g[g["model"] == m].set_index("origin")["err"]
            a.plot(e.index, 1e4 * (base ** 2 - e ** 2).cumsum(), color=C[m], lw=1.2, label=LABEL[m].split(" (")[0])
        a.axhline(0, color="k", lw=0.8)
        a.set_title(f"{h}-day horizon"); a.xaxis.set_major_locator(mdates.YearLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax[0].set_ylabel("Cumulative squared-error gain vs naive (×10⁻⁴)"); ax[2].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("Above zero = beating the random walk, below zero = losing to it", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "07_cumulative_error_vs_naive.png")


def fig_vol_forecast(df, var_fc):
    s = var_fc[(var_fc["horizon"] == 1) & (var_fc["origin"] >= pd.Timestamp(config.TEST_START))]
    fig, ax = plt.subplots(figsize=(10.5, 4))
    real = np.sqrt(df["rv_park"].rolling(5).mean() * config.TRADING_DAYS) * 100
    real = real[real.index >= pd.Timestamp(config.TEST_START)]
    ax.fill_between(real.index, real, color="#cfcfcf", label="Realised (5-day avg, range-based)")
    for m in ("ewma", "gjr_t"):
        g = s[s["model"] == m].set_index("origin")["cum_var"]
        ax.plot(g.index, 100 * np.sqrt(g * config.TRADING_DAYS), color=VOLC[m], lw=1.3, label=LABEL[m])
    ax.set_title("Volatility IS forecastable: next-day volatility forecast vs realised (annualised %)"); ax.set_ylabel("%"); ax.legend(ncol=3)
    save(fig, "08_volatility_forecast.png")


def fig_vol_losses(vm):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, proxy, title in zip(ax, ("squared_return", "parkinson"), ("vs squared return", "vs range-based (Parkinson) proxy")):
        g = vm[(vm["proxy"] == proxy)].pivot(index="model", columns="horizon", values="qlike")
        g = g.sub(g.loc["historical"], axis=1)
        g = g.reindex(["historical", "rolling21", "ewma", "garch_n", "gjr_t"])
        x = np.arange(len(g))
        for k, h in enumerate(config.HORIZONS):
            a.bar(x + (k - 1) * 0.27, g[h], width=0.27, label=f"{h}d", color=["#a8dadc", "#457b9d", "#1d3557"][k])
        a.axhline(0, color="k", lw=0.8)
        a.set_xticks(x); a.set_xticklabels([LABEL[m] for m in g.index], rotation=20)
        a.set_title(f"QLIKE, {title}"); a.set_ylabel("loss relative to historical (lower = better)")
    ax[0].legend(title="horizon")
    save(fig, "09_volatility_losses.png")


def fig_var(df, vt, vb):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    g = vt[(vt["model"] == "gjr_t") & (vt["origin"] >= pd.Timestamp(config.TEST_START))].set_index("origin")
    for lev, col in ((0.99, C["accent"]), (0.95, "#e9a03b")):
        s = g[g["level"] == lev]
        ax[0].plot(s.index, -100 * s["var"], color=col, lw=0.9, label=f"{int(lev * 100)}% VaR")
        hit = s[s["next_ret"] < -s["var"]]
        ax[0].scatter(hit.index, 100 * hit["next_ret"], color=col, s=18, zorder=3, edgecolor="k", lw=0.4)
    s = g[g["level"] == 0.99]
    ax[0].scatter(s.index, 100 * s["next_ret"], color="#555", s=2, zorder=2)
    ax[0].set_title("GJR-GARCH-t daily VaR: orange/red dots = breaches"); ax[0].set_ylabel("%")
    ax[0].legend(loc="lower left")
    v99 = vb[vb["level"] == 0.99].set_index("model").reindex(["rolling21", "ewma", "garch_n", "gjr_t", "hist_sim"])
    ax[1].bar([LABEL[m] for m in v99.index], v99["violations"], color=[VOLC[m] for m in v99.index])
    ax[1].axhline(v99["expected"].iloc[0], color="k", ls="--", lw=1)
    ax[1].set_title("99% VaR breaches (expected ≈ 7.5)"); ax[1].tick_params(axis="x", rotation=40)
    save(fig, "10_var_backtest.png")


def fig_intervals(isc):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for a, lev in zip(ax, config.INTERVAL_LEVELS):
        g = isc[isc["level"] == lev]
        for k, m in enumerate(("constant", "garch_normal", "garch_fhs")):
            s = g[g["method"] == m].set_index("horizon").reindex(config.HORIZONS)
            a.bar(np.arange(3) + (k - 1) * 0.26, 100 * s["coverage"], width=0.26, label=LABEL[m], color=["#8c8c8c", "#2a9d8f", "#1d3557"][k])
        a.axhline(100 * lev, color=C["accent"], lw=1.4, ls="--")
        a.set_ylim(70 if lev < 0.9 else 85, 100); a.set_xticks(range(3)); a.set_xticklabels([f"{h}d" for h in config.HORIZONS])
        a.set_title(f"Coverage of {int(lev * 100)}% prediction intervals (target = red line)"); a.set_ylabel("% of outcomes inside")
    ax[0].legend(fontsize=8, loc="lower right")
    save(fig, "11_interval_coverage.png")


def fig_strategy(rets, tab):
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    show = [("buy_and_hold", "Buy & hold", C["actual"]), ("vol_target", "Volatility-targeted", C["ensemble"]),
            ("ensemble_signal", "Ensemble signal", C["xgboost"]), ("arima_signal", "ARIMA signal", C["arima"])]
    for k, lab, col in show:
        eq = (1 + rets[k]).cumprod()
        ax[0].plot(eq.index, eq, color=col, lw=1.4, label=f"{lab} (Sharpe {tab.loc[k, 'sharpe']:.2f})")
        ax[1].plot(eq.index, 100 * (eq / eq.cummax() - 1), color=col, lw=1)
    ax[0].axhline(1, color="k", lw=0.6); ax[0].legend(); ax[0].set_ylabel("Growth of $1 (after costs)")
    ax[0].set_title(f"Long/flat back-test on the test period, {config.COST_BPS} bps cost per trade: nothing reliably beats buy & hold")
    ax[1].set_ylabel("Drawdown %")
    save(fig, "12_strategy_backtest.png")


def fig_outlook(df, outlook):
    last = pd.Timestamp(outlook["as_of"])
    fut = pd.bdate_range(last, periods=22)[1:]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    h = df["close"].iloc[-120:]
    ax.plot(h.index, h.values, color=C["actual"], lw=1.5, label="Close")
    fan = outlook["fan"]
    for lo, hi, al in (("0.05", "0.95", 0.15), ("0.1", "0.9", 0.25), ("0.25", "0.75", 0.4)):
        ax.fill_between(fut, [fan[str(i)][lo] for i in range(1, 22)], [fan[str(i)][hi] for i in range(1, 22)], color=C["ensemble"], alpha=al, lw=0,
                        label=f"{round((float(hi) - float(lo)) * 100)}% range")
    ax.plot(fut, [fan[str(i)]["0.5"] for i in range(1, 22)], color=C["ensemble"], lw=1.3, label="Median (random walk)")
    for hz, mk in zip(config.HORIZONS, ("o", "s", "D")):
        ax.scatter(fut[hz - 1], outlook["pred_price"]["ensemble"][str(hz)], marker=mk, color=C["xgboost"], zorder=5, s=36,
                   label="Ensemble point forecast" if hz == 1 else None)
    ax.set_title(f"Outlook from {outlook['as_of']}: a wide range around today's price, not a single number")
    ax.set_ylabel("USD"); ax.legend(ncol=3, fontsize=8, loc="lower left")
    save(fig, "13_latest_outlook.png")


def make_all(df, preds, frame, var_fc, vt, it, real, tests, rets, outlook, out):
    style()
    from src import evaluate, risk
    fig_price(df); fig_returns(df); fig_vol_clustering(df); fig_drawdown(df)
    fig_forecast_vs_actual(df, frame)
    fig_model_comparison(out["test"]); fig_cumulative_error(frame)
    fig_vol_forecast(df, var_fc); fig_vol_losses(out["vol_test"])
    vb = risk.var_backtest(vt, config.TEST_START)
    fig_var(df, vt, vb)
    fig_intervals(risk.interval_scores(it, config.TEST_START))
    tab = pd.read_csv(config.REPORTS_DIR / "strategy_stats.csv", index_col=0)
    fig_strategy(rets, tab)
    fig_outlook(df, outlook)
