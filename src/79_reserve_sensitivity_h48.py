"""Reserve-feature h=48 sensitivity, per the Reserve Sensitivity Protocol
(Projects/Dissertation-GB-BM/Reserve-Sensitivity-Protocol.md).

Comparison design (as specified in the protocol): existing h=48 target,
transformation, train/test chronology, rolling-window split, scoring code
(diebold_mariano from 05_lear_baseline.py) and headline evaluation metrics.
Fixed headline feature specification versus the same specification plus
the five reserve summaries, on the matched coverage period only. XGBoost
only, no new architecture or hyperparameter search, matching this
pipeline's existing precedent for a single-sensitivity comparison
(script 57 does the same for the availability sensitivity).

This script does not touch the final holdout, does not retrain or change
the headline models 05-08, and does not modify the feature-admissibility
rule already fixed in 78_build_reserve_features.py.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

RESERVE_FEATURES = ["reserve_mw_mean", "reserve_mw_min", "reserve_mw_max",
                     "reserve_mw_range", "reserve_mw_window_count"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    reserve = pd.read_parquet(PROC / "reserve_daily_features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    reserve["settlementDate"] = pd.to_datetime(reserve["settlementDate"])

    df = base.merge(reserve, on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + RESERVE_FEATURES + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)
    if df.duplicated(["settlementDate", "settlementPeriod"]).any():
        raise ValueError("Reserve merge produced duplicate settlement-period keys.")

    print(f"Matched sample: {len(df):,} SP rows, "
          f"{df['settlementDate'].nunique():,} days, "
          f"{df['settlementDate'].min().date()} to {df['settlementDate'].max().date()}")

    dates = df.settlementDate.sort_values().unique()
    test_dates = dates[dates > dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)]
    outputs = []
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        train = df[(df.settlementDate >= day - pd.Timedelta(days=lear.CALIB_DAYS)) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if len(train) < 1000 or test.empty:
            continue
        for name, features in (("baseline", baseline_features), ("reserve", baseline_features + RESERVE_FEATURES)):
            model = XGBRegressor(**xgb.XGB_PARAMS)
            model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())
            result = test[["settlementDate", "settlementPeriod", lear.TARGET]].copy()
            result["model"] = name
            result["prediction"] = model.predict(test[features].to_numpy())
            outputs.append(result)
        if index % 25 == 0:
            rate = (time.time() - started) / index
            print(f"{index}/{len(test_dates)} days, ~{rate * (len(test_dates) - index) / 60:.0f} min left", flush=True)

    predictions = pd.concat(outputs, ignore_index=True)
    pivot = predictions.pivot(index=["settlementDate", "settlementPeriod", lear.TARGET],
                               columns="model", values="prediction").reset_index()
    actual = pivot[lear.TARGET].to_numpy()
    rows = []
    for level, frame, target in (
        ("per_SP", pivot, lear.TARGET),
        ("per_day", pivot.groupby("settlementDate").agg(
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), reserve=("reserve", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "reserve"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), reserve=("reserve", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.reserve.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.reserve.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_reserve", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_reserve", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])

    predictions.to_parquet(PROC / "predictions_reserve_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "79_reserve_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "79_reserve_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
