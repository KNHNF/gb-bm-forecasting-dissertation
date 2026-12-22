"""Lagged temperature h=48 sensitivity, motivated by 11-Publication-Gaps.md's
own ranking (4 Sept 2026): "Temperature (heating/cooling demand), the
strongest of the three [untried ideas]... If one of these three gets
built, this is the one." Never built until now.

Feature: mean/min/max temperature LAGGED 1 day and 7 days (same-day
realised temperature is an outcome, not a forecast, inadmissible for
h=48 by the same reasoning already applied to demand and thermal
constraint cost, see 84_fetch_temperature.py's docstring).
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "temperature" / "central_england_daily_2019-2026.csv"
RESULTS = ROOT / "results"

TEMP_FEATURES = ["temp_mean_d1", "temp_mean_d7", "temp_min_d1", "temp_max_d1"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_lagged_temperature() -> pd.DataFrame:
    t = pd.read_csv(RAW).rename(columns={
        "time": "settlementDate", "temperature_2m_mean": "temp_mean",
        "temperature_2m_min": "temp_min", "temperature_2m_max": "temp_max"})
    t["settlementDate"] = pd.to_datetime(t["settlementDate"])

    lag1 = t[["settlementDate", "temp_mean", "temp_min", "temp_max"]].copy()
    lag1["settlementDate"] += pd.Timedelta(days=1)
    lag1 = lag1.rename(columns={"temp_mean": "temp_mean_d1", "temp_min": "temp_min_d1",
                                 "temp_max": "temp_max_d1"})

    lag7 = t[["settlementDate", "temp_mean"]].copy()
    lag7["settlementDate"] += pd.Timedelta(days=7)
    lag7 = lag7.rename(columns={"temp_mean": "temp_mean_d7"})

    return lag1.merge(lag7, on="settlementDate", how="outer")


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    temp = build_lagged_temperature()

    df = base.merge(temp, on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + TEMP_FEATURES + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)

    print(f"Matched sample: {len(df):,} SP rows, {df['settlementDate'].nunique():,} days, "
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
        for name, features in (("baseline", baseline_features), ("temperature", baseline_features + TEMP_FEATURES)):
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
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), temperature=("temperature", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "temperature"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), temperature=("temperature", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.temperature.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.temperature.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_temperature", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_temperature", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_temperature_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "85_temperature_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "85_temperature_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
