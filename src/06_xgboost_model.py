"""
XGBoost with the same rolling-window out-of-sample scheme as script 05.

Reuses 05_lear_baseline's admissible_features(), add_benchmarks(),
diebold_mariano() and evaluate() so the two models are scored on identical
terms (Lago et al. 2021 protocol). Only the fitting step differs: gradient-
boosted trees on the raw target instead of LASSO on an arcsinh-transformed
one. Trees do not need the variance-stabilising transform or feature
standardisation that LEAR uses; both are dropped here, which is itself a
modelling choice worth stating in the report (LEAR's transform is partly
compensating for LASSO's linearity, XGBoost does not need that crutch but
also cannot be directly compared "transform vs no transform" on that basis
alone).

Horizon (--horizon 1|48) and admissible features are identical to script 05:
h=1 uses all lag/roll features, h=48 excludes same-day-leaking lag1/lag2/
roll48, leaving only lag>=48 plus calendar. See 05's admissible_features()
docstring for the full leakage argument.

generation_availability is NOT in headline features.parquet. History is now
in fou2t14d_day_ahead_wide.parquet (2021-04 onward; see 09_fetch and
features_sensitivity_avail.parquet from 04). Pre-2021 dates are NULL.
Rerun 05-08 on the sensitivity file to score availability as a feature.

Inputs:  data/processed/features.parquet
Outputs: data/processed/predictions_xgb_h{H}.parquet
         results/06_xgb_metrics_h{H}.csv
"""

import argparse
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import mlflow_utils

# ---- IMPORT SHARED CODE FROM 05 ------------------------------------
# Filename starts with a digit, so it cannot be a normal import target.

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "lear_baseline", Path(__file__).parent / "05_lear_baseline.py")
lear = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lear)

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TARGET = lear.TARGET
CALIB_DAYS = lear.CALIB_DAYS
TEST_YEARS = lear.TEST_YEARS

# Fixed baseline hyperparameters, not tuned. A hyperparameter sweep (depth,
# learning rate, n_estimators) is future work; this establishes whether
# XGBoost beats LEAR at all before spending time tuning it.
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
)


# ---- ROLLING XGBOOST ------------------------------------------------

def run_xgb(df: pd.DataFrame, features: list[str], horizon: int,
            calib_days: int = CALIB_DAYS, max_days: int | None = None) -> pd.DataFrame:
    """Daily refit on a rolling window, forecast every SP of the test day.

    Same calibration/test split logic as run_lear in 05: the gap between
    the calibration window (ends D-1) and the target day D enforces the
    horizon, so a single fit produces the whole day's forecast.

    max_days truncates the test period to its first N days for a fast
    tracking smoke test; leave None for the real evaluation run.
    """
    dates = df["settlementDate"].sort_values().unique()
    test_start = dates[-1] - pd.DateOffset(years=TEST_YEARS)
    test_dates = dates[dates > test_start]
    if max_days is not None:
        test_dates = test_dates[:max_days]

    print(f"Horizon h={horizon}, {len(features)} admissible features")
    print(f"Test period: {test_dates[0].date()} to {test_dates[-1].date()} "
          f"({len(test_dates)} days)")

    preds = []
    t0 = time.time()
    for i, day in enumerate(test_dates):
        calib_start = day - pd.Timedelta(days=calib_days)
        train = df[(df["settlementDate"] >= calib_start)
                   & (df["settlementDate"] < day)]
        test = df[df["settlementDate"] == day]
        if test.empty or len(train) < 1000:
            continue

        X_train = train[features].to_numpy()
        y_train = train[TARGET].to_numpy()
        X_test = test[features].to_numpy()

        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X_train, y_train)
        y_hat = model.predict(X_test)

        out = test[["settlementDate", "settlementPeriod", TARGET]].copy()
        out["pred_xgb"] = y_hat
        preds.append(out)

        if (i + 1) % 50 == 0:
            rate = (time.time() - t0) / (i + 1)
            print(f"  {i + 1}/{len(test_dates)} days "
                  f"({rate:.2f} s/day, ~{rate * (len(test_dates) - i - 1) / 60:.0f} min left)",
                  flush=True)

    return pd.concat(preds, ignore_index=True)


# ---- MAIN -------------------------------------------------------------

FEATURES_TAG = os.environ.get("GBBM_FEATURES_TAG", "")  # "_aligned" reads features_aligned.parquet and tags outputs


def run(horizon: int, calib_days: int = CALIB_DAYS, max_days: int | None = None):
    df = pd.read_parquet(PROC / f"features{FEATURES_TAG}.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    features = lear.admissible_features(df, horizon)
    print(f"Loaded {len(df)} rows, calib window {calib_days} days")

    params = {"horizon": horizon, "calib_days": calib_days,
              "test_years": TEST_YEARS, "n_features": len(features),
              "max_days": max_days, **XGB_PARAMS}
    with mlflow_utils.tracked_run("xgb", params):
        preds = run_xgb(df, features, horizon, calib_days, max_days)
        preds = lear.add_benchmarks(preds, df)

        suffix = f"h{horizon}" if calib_days == CALIB_DAYS else f"h{horizon}_c{calib_days}"
        if max_days is not None:
            suffix += f"_smoke{max_days}"
        suffix += FEATURES_TAG
        pred_path = PROC / f"predictions_xgb_{suffix}.parquet"
        preds.to_parquet(pred_path, index=False)
        print(f"\nSaved {len(preds)} predictions to {pred_path}")

        metrics, dm_results = lear.evaluate(preds, horizon, model_name="xgb", pred_col="pred_xgb")
        met_path = RESULTS / f"06_xgb_metrics_{suffix}.csv"
        metrics.to_csv(met_path, index=False)
        print(f"Saved metrics to {met_path}")

        mlflow_utils.log_eval_results(metrics, dm_results)
        mlflow_utils.log_output_files([pred_path, met_path])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=48,
                    choices=[1, 48],
                    help="1 = one-step-ahead, 48 = day-ahead (default)")
    ap.add_argument("--calib", type=int, default=CALIB_DAYS,
                    help="rolling calibration window in days")
    ap.add_argument("--max-days", type=int, default=None,
                    help="smoke test: use only the first N test days")
    args = ap.parse_args()
    run(args.horizon, args.calib, args.max_days)
