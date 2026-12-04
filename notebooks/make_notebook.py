"""Builds notebooks/01_tsla_forecasting_walkthrough.ipynb. Run from the project root:
    python notebooks/make_notebook.py
then execute it with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_tsla_forecasting_walkthrough.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Tesla (TSLA): a walk-forward forecasting study

**Question.** Can models forecast Tesla's price, and what *can* be forecast reliably?

This notebook is the readable walkthrough. All heavy work is done by `python run_pipeline.py`; here we load the saved results and look at them.
Everything is evaluated on a time-ordered **test period that was never used for tuning**."""),
code("""import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
from src import config, data_prep, features, evaluate
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
df, info = data_prep.prepare()
info"""),
md("## 1. The data\nDaily open/high/low/close/volume, split-adjusted. Hard validation checks run on load (sorted unique dates, no NaN, positive prices, close inside the high-low range)."),
code("""display(df[["open","high","low","close","volume"]].describe().round(2))
display(Image(str(config.FIG_DIR / "01_price_history.png")))"""),
md("""## 2. What the statistics say (and why the models look the way they do)
* Prices are **non-stationary** (unit root), returns are stationary -> we model *returns*, never raw prices.
* Returns show almost **no linear autocorrelation**, but squared returns do -> *volatility clusters* and GARCH is justified.
* Returns have **fat tails** (Jarque-Bera rejects normality) -> use Student-t / empirical quantiles for risk."""),
code("""pd.read_csv(config.REPORTS_DIR / "stationarity_tests.csv").round(4)"""),
code("""display(Image(str(config.FIG_DIR / "02_returns_distribution.png")))
display(Image(str(config.FIG_DIR / "03_volatility_clustering.png")))"""),
md("""## 3. The protocol that keeps the results honest
| Period | Dates | Used for |
|---|---|---|
| Train + tuning | up to 2020-12-31 | hyper-parameters by time-series CV |
| Validation | 2021-01-01 to 2023-07-31 | sanity checks |
| **Test** | 2023-08-01 onwards | final score, touched once |

Models are re-fitted every 21 trading days on an expanding window. A training row is used only if its target was already known at the forecast origin."""),
code("""# Features at day t use only prices up to t. Proof by experiment: change the future, the past must not move.
X = features.build_features(df)
alt = df[data_prep.REQUIRED].copy()
alt.iloc[2001:] *= 3
X2 = features.build_features(data_prep.add_returns(alt))
print("max change in past features after altering the future:", float((X.iloc[:2001] - X2.iloc[:2001]).abs().max().max()))
X.dropna().tail(3).round(4).T"""),
md("## 4. Forecast accuracy on the test period"),
code("""tm = pd.read_csv(config.REPORTS_DIR / "forecast_metrics_test.csv")
cols = ["model","horizon","rmse_price","mape_pct","rel_rmse_vs_naive","oos_r2_vs_zero","directional_acc","dm_p_value"]
tm[cols].round(4).sort_values(["horizon","rel_rmse_vs_naive"])"""),
code("""display(Image(str(config.FIG_DIR / "05_forecast_vs_actual.png")))
display(Image(str(config.FIG_DIR / "06_model_comparison.png")))
display(Image(str(config.FIG_DIR / "07_cumulative_error_vs_naive.png")))"""),
md("""**Take-away.** Every model's forecast is essentially *yesterday's price*: relative RMSE sits at 1.00 and the Diebold-Mariano test finds no model significantly better than the random walk.
That is the correct, expected result for a heavily traded stock, and a project that claims otherwise has almost certainly leaked future information."""),
md("## 5. What *is* forecastable: volatility"),
code("""vm = pd.read_csv(config.REPORTS_DIR / "vol_metrics_test.csv")
vm[vm.proxy == "squared_return"].pivot(index="model", columns="horizon", values="qlike").round(4)"""),
code("""display(Image(str(config.FIG_DIR / "08_volatility_forecast.png")))
display(Image(str(config.FIG_DIR / "09_volatility_losses.png")))"""),
md("## 6. Risk: Value-at-Risk and prediction intervals"),
code("""display(pd.read_csv(config.REPORTS_DIR / "var_backtest_test.csv").round(3))
display(Image(str(config.FIG_DIR / "10_var_backtest.png")))
display(pd.read_csv(config.REPORTS_DIR / "interval_scores_test.csv").round(3).head(12))
display(Image(str(config.FIG_DIR / "11_interval_coverage.png")))"""),
md("## 7. Does it make money?\nA long/flat back-test with trading costs and bootstrap confidence intervals on the Sharpe ratio."),
code("""display(pd.read_csv(config.REPORTS_DIR / "strategy_stats.csv", index_col=0).round(3))
display(Image(str(config.FIG_DIR / "12_strategy_backtest.png")))"""),
md("## 8. Latest outlook\nThe honest forecast is a range, not a number."),
code("""import json
o = json.load(open(config.PROCESSED_DIR / "latest_outlook.json"))
print("As of", o["as_of"], "close", round(o["last_close"], 2))
print("GARCH next-day vol:", round(100*o["garch"]["daily_vol_next"], 2), "%   VaR95/99:", {k: round(v,1) for k,v in o["var_1d_pct"].items()})
display(Image(str(config.FIG_DIR / "13_latest_outlook.png")))"""),
md("""## 9. Conclusions
1. **Price direction: no edge.** Seven models, three horizons, three out-of-sample years: none significantly beats "tomorrow = today".
2. **Volatility: real skill.** GARCH models give the lowest loss against squared returns and all dynamic models beat a rolling 21-day estimate; EWMA ranks first on the range-based proxy.
3. **Tail risk: fat tails matter.** Only the Student-t GJR-GARCH (and historical simulation) produce the right number of 99% VaR breaches.
4. **Trading on the forecasts does not beat buy & hold** once costs and sampling noise are included.
5. **Where to go next:** realised-volatility (HAR) models with intraday data, macro/earnings features, regime-switching models, other tickers."""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "notebooks/01_tsla_forecasting_walkthrough.ipynb")
print("notebook written")
