# Tesla (TSLA) Time-Series Forecasting: an honest walk-forward study

**Can machine learning predict Tesla's stock price? Short answer: no, and this project proves it properly. What *can* be forecast is volatility and tail risk, and the models for that work.**

> 🔴 **Live app:** https://tesla-stock-forecasting-volatility-risk-analysis.streamlit.app/   ·  📓 [Notebook walkthrough](notebooks/01_tsla_forecasting_walkthrough.ipynb)  ·  ⚠️ Educational project, not financial advice.

I compared seven forecasting models (naive random walk, drift, ARIMA, Ridge, XGBoost, a neural net, and an ensemble) on 16 years of daily TSLA data using **walk-forward validation** with three completely untouched test years, then built volatility, Value-at-Risk and prediction-interval models on top, and finally back-tested trading on the forecasts.

## Headline findings

| Question | Answer |
|---|---|
| Does any model beat "tomorrow = today"? | **No.** 0 of 18 model × horizon combinations are significantly better (Diebold-Mariano test). 1-day RMSE ≈ $11.04 (2.7% MAPE) for every model. |
| Is volatility forecastable? | **Yes.** GARCH models have the lowest QLIKE loss against squared returns, and every dynamic model beats a rolling or historical estimate against the range-based proxy (where EWMA ranks first). |
| Is tail risk modelled correctly? | **Only with fat tails.** Normal-based 99% VaR breaches 14 times in 754 days (expected 7.5, fails Kupiec test). GJR-GARCH with Student-t errors: 7 breaches, passes both Kupiec and Christoffersen tests. |
| Are the prediction intervals trustworthy? | **Yes.** Empirical coverage of the 95% intervals is 93 to 97% at 1, 5 and 21 days. |
| Does trading the forecasts make money? | **No better than buy & hold** once costs are included; bootstrap confidence intervals overlap heavily. |

Most stock-prediction projects on GitHub report a beautiful chart where the prediction line hugs the actual price. That chart is an illusion: any model that outputs *yesterday's price* produces it. This project tests against that benchmark, with statistical tests, and reports the result honestly.

## What makes this project different

- **Leak-free by construction.** Time-based split (no random shuffling), features use only past prices (unit-tested by changing the future and checking the past does not move), and a training row is used only if its target was already known at the forecast date.
- **Walk-forward evaluation.** Expanding window, models re-fitted every 21 trading days, 1/5/21-day horizons, 754 daily test origins per model.
- **The right benchmark.** Every model is compared with the random walk using relative RMSE, out-of-sample R², directional accuracy against the always-up rate, and the **Diebold-Mariano test** (Newey-West variance, small-sample correction).
- **Beyond the price:** volatility models (EWMA, GARCH, GJR-GARCH-t) scored with QLIKE, **VaR back-tests** (Kupiec and Christoffersen), **prediction intervals** scored by coverage and Winkler score.
- **Economic reality check:** long/flat strategy with transaction costs, volatility targeting and block-bootstrap confidence intervals for the Sharpe ratio.
- **Engineering:** one command runs everything, 18 unit tests, executed notebook, an interactive Streamlit app that needs no pickled model files.

<!-- RESULTS:START -->
*Test period: 2023-08-01 to 2026-08-04 (754 daily forecast origins per model, never used for tuning). Data: 4,049 trading days, 2010-06-29 to 2026-08-04. Walk-forward = expanding window, re-fitted every 21 trading days.*

### 1. Can anything beat "tomorrow = today"? (price forecasts)

| Horizon | Model | RMSE ($) | MAPE (%) | RMSE vs naive | OOS R² (log-return) | Direction hit-rate | Diebold-Mariano p |
|---|---|---|---|---|---|---|---|
| 1d | Naive (random walk) | 11.04 | 2.66 | 1.000 | +0.000 | n/a | n/a |
| 1d | Drift | 11.06 | 2.66 | 1.001 | -0.001 | 50.3% (always-up: 50.3%) | 0.681 |
| 1d | ARIMA | 11.05 | 2.66 | 1.000 | -0.000 | 49.9% (always-up: 50.3%) | 0.050 |
| 1d | Ridge | 11.05 | 2.66 | 1.000 | +0.000 | 50.0% (always-up: 50.3%) | 0.969 |
| 1d | XGBoost | 11.07 | 2.67 | 1.003 | -0.004 | 50.8% (always-up: 50.3%) | 0.446 |
| 1d | Neural net (MLP) | 11.06 | 2.66 | 1.002 | -0.002 | 50.3% (always-up: 50.3%) | 0.591 |
| 1d | Ensemble | 11.05 | 2.66 | 1.001 | -0.000 | 50.0% (always-up: 50.3%) | 0.862 |
| 21d | Naive (random walk) | 47.84 | 11.88 | 1.000 | +0.000 | n/a | n/a |
| 21d | Drift | 49.02 | 12.54 | 1.025 | -0.015 | 50.8% (always-up: 50.8%) | 0.782 |
| 21d | ARIMA | 47.83 | 11.88 | 1.000 | +0.000 | 49.5% (always-up: 50.8%) | 0.859 |
| 21d | Ridge | 48.57 | 12.42 | 1.015 | +0.003 | 50.8% (always-up: 50.8%) | 0.958 |
| 21d | XGBoost | 49.38 | 12.71 | 1.032 | -0.017 | 50.8% (always-up: 50.8%) | 0.819 |
| 21d | Neural net (MLP) | 48.73 | 12.38 | 1.019 | +0.007 | 51.6% (always-up: 50.8%) | 0.914 |
| 21d | Ensemble | 48.24 | 12.24 | 1.008 | +0.013 | 50.8% (always-up: 50.8%) | 0.793 |

**Reading it:** 0 of 18 model/horizon combinations beat the naive forecast at the 5% level (Diebold-Mariano). The best 1-day RMSE ratio is 1.0001 (ARIMA), i.e. a tie. This is the expected result for a liquid stock and is the main lesson of the project: the value is in measuring that honestly, not in a fake accuracy number. RMSE in dollars and R² on log-returns can disagree at 21 days because dollar errors are dominated by high-price periods; neither difference is statistically significant.

### 2. Volatility IS forecastable (next-day variance, QLIKE vs squared return, lower is better)

| Model | 1d (sq. return) | 5d (sq. return) | 21d (sq. return) | 1d (range proxy) |
|---|---|---|---|---|
| Historical | -5.6168 | -5.6135 | -5.6146 | -6.0453 |
| Rolling 21d | -5.5366 | -5.5487 | -5.5303 | -6.0991 |
| EWMA | -5.6122 | -5.6172 | -5.6099 | -6.1155 |
| GARCH-N | -5.6546 | -5.6533 | -5.6488 | -6.1017 |
| GJR-GARCH-t | -5.6523 | -5.6534 | -5.6487 | -6.0814 |

**Reading it:** against squared returns the GARCH family wins (GARCH-N best at 1 day); against the less noisy range-based proxy EWMA edges ahead and every dynamic model beats the historical estimate (EWMA only ties it against squared returns). The range proxy ignores overnight gaps, so the two proxies disagree on the winner; I report both instead of picking one.

### 3. Value-at-Risk back-test (1-day, test period)

| Level | Model | Breaches | Kupiec p | Christoffersen p | Coverage test |
|---|---|---|---|---|---|
| 95% | Rolling 21d | 40 (expected 37.7) | 0.703 | 0.927 | pass |
| 95% | EWMA | 37 (expected 37.7) | 0.907 | 0.489 | pass |
| 95% | GARCH-N | 27 (expected 37.7) | 0.060 | 0.973 | pass |
| 95% | GJR-GARCH-t | 35 (expected 37.7) | 0.648 | 0.581 | pass |
| 95% | Historical sim. | 32 (expected 37.7) | 0.329 | 0.736 | pass |
| 95% | Historical | 25 (expected 37.7) | 0.024 | 0.190 | FAIL |
| 99% | Rolling 21d | 14 (expected 7.5) | 0.035 | 0.466 | FAIL |
| 99% | EWMA | 14 (expected 7.5) | 0.035 | 0.466 | FAIL |
| 99% | GARCH-N | 14 (expected 7.5) | 0.035 | 0.466 | FAIL |
| 99% | GJR-GARCH-t | 7 (expected 7.5) | 0.841 | 0.717 | pass |
| 99% | Historical sim. | 6 (expected 7.5) | 0.559 | 0.756 | pass |
| 99% | Historical | 13 (expected 7.5) | 0.070 | 0.499 | pass |

**Reading it:** at 99% the models that comfortably pass the coverage test (Kupiec p above 0.20) are: GJR-GARCH-t, Historical sim.. Models that assume normal returns breach about twice as often as promised, which is what fat tails do. GJR-GARCH with Student-t errors gets the tail right.

### 4. Prediction intervals: coverage of the realised h-day return

| Nominal | Horizon | Constant vol | GARCH normal | GARCH FHS |
|---|---|---|---|---|
| 80% | 1d | 85.8% / 0.131 | 85.4% / 0.129 | 81.6% / 0.128 |
| 80% | 5d | 84.7% / 0.299 | 84.1% / 0.293 | 84.1% / 0.295 |
| 80% | 21d | 83.5% / 0.596 | 83.7% / 0.585 | 83.7% / 0.606 |
| 95% | 1d | 95.2% / 0.210 | 95.5% / 0.203 | 95.2% / 0.204 |
| 95% | 5d | 93.3% / 0.446 | 94.1% / 0.437 | 94.8% / 0.445 |
| 95% | 21d | 94.0% / 0.831 | 94.1% / 0.807 | 96.9% / 0.823 |

*Cells show empirical coverage / Winkler interval score (lower is better).* Intervals are centred on today's price, because no mean forecast earned the right to move the centre.

### 5. Does it make money? Long/flat back-test (after 10 bps costs)

| Strategy | CAGR | Volatility | Sharpe | Sharpe 95% CI | Max drawdown | Trades/yr (turnover) |
|---|---|---|---|---|---|---|
| Buy & hold | 7.8% | 58.5% | 0.42 | [-0.50, 1.56] | -53.8% | 0.0 |
| ARIMA signal | -16.0% | 43.5% | -0.18 | [-1.21, 1.07] | -56.9% | 126.7 |
| Drift signal | 7.8% | 58.5% | 0.42 | [-0.50, 1.56] | -53.8% | 0.0 |
| Ensemble signal | 3.9% | 58.2% | 0.35 | [-0.59, 1.53] | -57.1% | 5.3 |
| MLP signal | 7.8% | 58.5% | 0.42 | [-0.50, 1.56] | -53.8% | 0.0 |
| Ridge signal | 5.0% | 58.4% | 0.37 | [-0.55, 1.52] | -53.8% | 4.0 |
| XGBoost signal | 3.1% | 56.7% | 0.33 | [-0.64, 1.54] | -54.8% | 32.1 |
| Volatility-targeted | 2.7% | 54.5% | 0.32 | [-0.62, 1.51] | -52.2% | 1.7 |

**Reading it:** no strategy has a Sharpe ratio distinguishable from buy & hold (block-bootstrap intervals overlap heavily and the difference intervals include 0). Naive sign-of-forecast trading mostly pays costs. Volatility targeting trims risk a little but does not raise the Sharpe ratio on this sample. Research illustration only, not trading advice.

### 6. Latest outlook (as of 2026-08-04, close $327.35)

- GJR-GARCH-t expects next-day volatility of **4.18%** (66% annualised); average over the next 21 days 66% annualised.
- 1-day VaR: 95% = **6.3%**, 99% = **11.1%** of the position.
- 21-day 80% range: **$256 to $418** around a median of $327 (random-walk centre).
- Ensemble point forecast: $327.59 (1d), $328.41 (5d), $335.05 (21d), which the test above shows is indistinguishable from the current price.

<!-- RESULTS:END -->

## Figures

| | |
|---|---|
| ![price](reports/figures/01_price_history.png) | ![returns](reports/figures/02_returns_distribution.png) |
| ![vol](reports/figures/03_volatility_clustering.png) | ![forecast](reports/figures/05_forecast_vs_actual.png) |
| ![cmp](reports/figures/06_model_comparison.png) | ![cse](reports/figures/07_cumulative_error_vs_naive.png) |
| ![volf](reports/figures/08_volatility_forecast.png) | ![var](reports/figures/10_var_backtest.png) |
| ![int](reports/figures/11_interval_coverage.png) | ![strat](reports/figures/12_strategy_backtest.png) |

![outlook](reports/figures/13_latest_outlook.png)

### The app

| | |
|---|---|
| ![app1](reports/app_1_overview.png) | ![app2](reports/app_2_leaderboard.png) |
| ![app3](reports/app_3_volatility_risk.png) | ![app4](reports/app_4_strategy.png) |

## Method

**Data.** Daily open/high/low/close/volume for TSLA, 2010-06-29 to 2026-08-04 (4,049 trading days), split-adjusted. Hard validation checks run on load. The file was cross-checked against a second independent source over 1,496 overlapping days (maximum relative difference in close < 3×10⁻⁵).

**Protocol.**

| Period | Dates | Used for |
|---|---|---|
| Train + tuning | up to 2020-12-31 | hyper-parameters chosen by time-series cross-validation |
| Validation | 2021-01-01 to 2023-07-31 | sanity checks |
| **Test** | 2023-08-01 to 2026-08-04 | final score, evaluated once |

**Models.** Naive (random walk) · Drift · ARMA(1,0) on log returns (order by AIC before 2021) · Ridge · XGBoost · MLP neural net · equal-weight Ensemble. ML models use 20 causal technical features (lagged returns, momentum, volatility, RSI, MACD, Bollinger %B, volume z-score, range, gap, distance from 200-day average, drawdown) and a direct multi-horizon target `log(P[t+h]/P[t])`.

**Volatility and risk.** Historical, rolling-21, EWMA(0.94), GARCH(1,1) and GJR-GARCH(1,1,1)-t (parameters re-estimated monthly, variance updated daily); QLIKE loss against two realised-variance proxies; 1-day VaR at 95% and 99% with Kupiec and Christoffersen tests; interval methods: constant volatility, GARCH-normal, GARCH filtered historical simulation.

## Project structure

```
tsla-forecasting/
├── run_pipeline.py            # one command: EDA -> tune -> walk-forward -> evaluate -> report
├── src/
│   ├── config.py              # paths, dates, horizons, seeds
│   ├── download_data.py       # fetch prices
│   ├── data_prep.py           # load, validate, returns
│   ├── features.py            # causal features and targets
│   ├── models.py              # baselines, ARIMA, ML models, walk-forward engine
│   ├── volatility.py          # EWMA / GARCH / GJR-GARCH walk-forward
│   ├── risk.py                # VaR, Kupiec, Christoffersen, prediction intervals
│   ├── evaluate.py            # metrics, Diebold-Mariano, QLIKE
│   ├── strategy.py            # long/flat back-test with costs and bootstrap
│   ├── eda.py                 # statistics and tests
│   ├── plots.py, report.py    # figures and README results
├── app/streamlit_app.py       # 6-page interactive app
├── tests/test_pipeline.py     # 18 tests incl. leakage tests
├── notebooks/                 # executed walkthrough
├── data/  models/  reports/   # inputs, model card, tables and figures
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
python -m src.download_data       # optional: data/raw/TSLA.csv is already included
python run_pipeline.py            # about 2 minutes
pytest -q
streamlit run app/streamlit_app.py
```

Tested with Python 3.13 and the exact versions in `constraints-tested.txt`.

## Limitations and next steps

- One stock and one regime; results on other tickers or crises may differ.
- Only price-derived features. Earnings, macro, news sentiment and options data are natural extensions, though the efficient-market result suggests gains would be small.
- Costs are a flat basis-point assumption; no slippage, taxes or borrowing costs. Cash earns 0%.
- Volatility proxies disagree slightly on the best model (EWMA vs GARCH), which is reported rather than hidden.
- Next: realised-volatility (HAR) models with intraday data, regime-switching models, LSTM/Transformer baselines, more tickers.

## Data and licence

Price data are public daily market quotes, originally derived from Yahoo Finance and obtained from a public GitHub CSV (see `src/config.py`). `python -m src.download_data --source yfinance` refreshes them to today (results will then differ from those shown). Code is MIT licensed.

*This repository is for education and portfolio purposes. It is not investment advice.*
