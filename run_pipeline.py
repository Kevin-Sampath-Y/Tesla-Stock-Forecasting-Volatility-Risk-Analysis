"""
Run the whole project end to end:

    python -m src.download_data        # once: fetch the public price file
    python run_pipeline.py             # EDA -> tune -> walk-forward -> evaluate -> report  (a few minutes)
    python run_pipeline.py --fast      # quick smoke run: shorter tuning grid, ARIMA/Ridge/XGBoost only
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from src import (config, data_prep, eda, evaluate, features, models, plots, report, risk, strategy, volatility)

ML = ("ridge", "xgboost", "mlp")


def step(title: str) -> float:
    print(f"\n== {title}")
    return time.time()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip the MLP and use a tiny tuning grid")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    for d in (config.PROCESSED_DIR, config.REPORTS_DIR, config.FIG_DIR, config.MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t = step("1/7 Load, validate, explore")
    df, info = data_prep.prepare()
    X, Y = features.build_features(df), features.make_targets(df, config.HORIZONS)
    summ, tests = eda.summary_stats(df), eda.stationarity_and_structure(df)
    summ.to_csv(config.REPORTS_DIR / "summary_stats.csv")
    tests.to_csv(config.REPORTS_DIR / "stationarity_tests.csv", index=False)
    print(f"   {info['rows']:,} days {info['start']} -> {info['end']}  ({time.time() - t:.1f}s)")

    t = step("2/7 Choose hyper-parameters on data before " + config.VAL_START)
    order = models.select_arima_order(df)
    members = [m for m in ML if not (args.fast and m == "mlp")]
    best = {m: {h: models.tune(df, X, Y[f"y{h}"], m, h, folds=3 if args.fast else 4) for h in config.HORIZONS} for m in members}
    print(f"   ARMA order {order}; tuned {', '.join(members)}  ({time.time() - t:.0f}s)")

    t = step("3/7 Walk-forward forecasts (expanding window, monthly refit)")
    origins = models.origin_positions(df, config.VAL_START)
    parts = [models.naive(df, origins, config.HORIZONS), models.drift(df, origins, config.HORIZONS),
             models.arima(df, origins, config.HORIZONS, order=(order[0], 0, order[1]))]
    for m in members:
        parts.append(models.ml_walkforward(df, X, Y, m, origins, config.HORIZONS, params=best[m]))
    preds = pd.concat(parts, ignore_index=True)
    preds = pd.concat([preds, models.ensemble(preds, members=("arima",) + tuple(members))], ignore_index=True)
    preds.to_csv(config.PROCESSED_DIR / "walkforward_predictions.csv", index=False)
    print(f"   {preds['model'].nunique()} models x {len(config.HORIZONS)} horizons x {len(origins)} origins  ({time.time() - t:.0f}s)")

    t = step("4/7 Volatility models and risk")
    var_fc, nu = volatility.forecast_variance(df, config.MIN_TRAIN)
    var_fc.to_csv(config.PROCESSED_DIR / "variance_forecasts.csv", index=False)
    real = volatility.realised_targets(df)
    vt = risk.var_table(df, var_fc, nu)
    vt.to_csv(config.PROCESSED_DIR / "var_series.csv", index=False)
    it = risk.interval_table(df, var_fc)
    print(f"   {var_fc['model'].nunique()} variance models  ({time.time() - t:.0f}s)")

    t = step("5/7 Evaluate")
    frame = evaluate.attach_actual(preds, df)
    out = {}
    for period in ("validation", "test"):
        fm = evaluate.forecast_metrics(evaluate.period_filter(frame, period))
        fm.insert(0, "period", period)
        out[period] = fm
        fm.to_csv(config.REPORTS_DIR / f"forecast_metrics_{period}.csv", index=False)
        vm = evaluate.vol_metrics(var_fc, real, period)
        vm.to_csv(config.REPORTS_DIR / f"vol_metrics_{period}.csv", index=False)
        out[f"vol_{period}"] = vm
    vb = risk.var_backtest(vt, config.TEST_START)
    vb.to_csv(config.REPORTS_DIR / "var_backtest_test.csv", index=False)
    isc = risk.interval_scores(it, config.TEST_START)
    isc.to_csv(config.REPORTS_DIR / "interval_scores_test.csv", index=False)
    print(out["test"].query("horizon == 1")[["model", "rel_rmse_vs_naive", "oos_r2_vs_zero", "dm_p_value"]].round(4).to_string(index=False))

    t = step("6/7 Strategy back-test (long/flat, with costs)")
    w = strategy.build_weights(df, preds, var_fc)
    rets, tab = strategy.run(df, w)
    ci = {n: strategy.block_bootstrap_sharpe(rets[n]) for n in rets}
    ci_vs = {n: strategy.block_bootstrap_sharpe(rets[n], rets["buy_and_hold"]) for n in rets if n != "buy_and_hold"}
    tab["sharpe_ci_low"] = [ci[n][0] for n in tab.index]
    tab["sharpe_ci_high"] = [ci[n][1] for n in tab.index]
    tab["sharpe_diff_vs_bh_low"] = [ci_vs[n][0] if n in ci_vs else np.nan for n in tab.index]
    tab["sharpe_diff_vs_bh_high"] = [ci_vs[n][1] if n in ci_vs else np.nan for n in tab.index]
    tab.to_csv(config.REPORTS_DIR / "strategy_stats.csv")
    pd.DataFrame({n: w[n] for n in w if not n.startswith("_")}).to_csv(config.PROCESSED_DIR / "strategy_weights.csv")
    print(tab[["cagr", "ann_vol", "sharpe", "max_drawdown"]].round(3).to_string())

    t = step("7/7 Latest outlook, figures, report")
    outlook = report.latest_outlook(df, X, Y, members, best, order)
    if not args.no_plots:
        plots.make_all(df, preds, frame, var_fc, vt, it, real, tests, rets, outlook, out)
    meta = {"data": info, "arma_order": list(order), "best_params": {m: {str(h): {k: str(v) for k, v in p.items()} for h, p in d.items()} for m, d in best.items()},
            "val_start": config.VAL_START, "test_start": config.TEST_START, "horizons": list(config.HORIZONS),
            "refit_every": config.REFIT_EVERY, "cost_bps": config.COST_BPS, "vol_target_annual": float(w["_target_vol"].iloc[0])}
    (config.MODELS_DIR / "model_card.json").write_text(json.dumps(meta, indent=2, default=float))
    (config.PROCESSED_DIR / "latest_outlook.json").write_text(json.dumps(outlook, indent=2, default=float))
    text = report.build_text(info, summ, tests, out, vb, isc, tab, outlook, order, w)
    report.write(text)
    print(f"\nAll done in {time.time() - t0:.0f}s. Next: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
