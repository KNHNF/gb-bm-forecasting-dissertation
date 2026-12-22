"""Heating/cooling degree days as an h=48 sensitivity (item A4 on the
vault's candidate list): a genuinely DIFFERENT construction from the raw
lagged temperature already tested and found to significantly HURT the
model (src/85, per-SP p=0.0052, per-day p=0.00035). Degree days are the
standard demand-forecasting transform (not the raw temperature reading):
HDD = max(0, base - T), CDD = max(0, T - base), a piecewise-linear
nonlinearity that raw mean/min/max temperature does not directly encode,
and the standard construct in utility demand forecasting specifically
(unlike raw temperature, which is a general meteorological reading).

Base temperature: 15.5C, the UK/CIBSE convention (distinct from the
18.3C US convention), the threshold below which UK heating demand
measurably increases.

Same admissibility and lag choice as src/85 (lag 1 day and lag 7 days,
same-day realised temperature is an outcome not a forecast, inadmissible
for h=48), reusing the same raw temperature CSV, no new data fetch.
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

BASE_TEMP_C = 15.5  # UK/CIBSE convention
DEGREE_DAY_FEATURES = ["hdd_d1", "cdd_d1", "hdd_d7", "cdd_d7"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_lagged_degree_days() -> pd.DataFrame:
    t = pd.read_csv(RAW).rename(columns={"time": "settlementDate", "temperature_2m_mean": "temp_mean"})
    t["settlementDate"] = pd.to_datetime(t["settlementDate"])
    t["hdd"] = (BASE_TEMP_C - t["temp_mean"]).clip(lower=0)
    t["cdd"] = (t["temp_mean"] - BASE_TEMP_C).clip(lower=0)

    lag1 = t[["settlementDate", "hdd", "cdd"]].copy()
    lag1["settlementDate"] += pd.Timedelta(days=1)
    lag1 = lag1.rename(columns={"hdd": "hdd_d1", "cdd": "cdd_d1"})

    lag7 = t[["settlementDate", "hdd", "cdd"]].copy()
    lag7["settlementDate"] += pd.Timedelta(days=7)
    lag7 = lag7.rename(columns={"hdd": "hdd_d7", "cdd": "cdd_d7"})

    return lag1.merge(lag7, on="settlementDate", how="outer")


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    dd = build_lagged_degree_days()

    print(f"Base temperature: {BASE_TEMP_C}C (UK/CIBSE convention)")
    print(f"HDD (lag1) summary: mean={dd['hdd_d1'].mean():.1f}, max={dd['hdd_d1'].max():.1f}, "
          f"days with HDD>0: {(dd['hdd_d1'] > 0).mean():.1%}")
    print(f"CDD (lag1) summary: mean={dd['cdd_d1'].mean():.1f}, max={dd['cdd_d1'].max():.1f}, "
          f"days with CDD>0: {(dd['cdd_d1'] > 0).mean():.1%}")

    df = base.merge(dd, on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + DEGREE_DAY_FEATURES + [lear.TARGET]).sort_values(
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
        for name, features in (("baseline", baseline_features), ("degree_days", baseline_features + DEGREE_DAY_FEATURES)):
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
    rows = []
    for level, frame, target in (
        ("per_SP", pivot, lear.TARGET),
        ("per_day", pivot.groupby("settlementDate").agg(
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), degree_days=("degree_days", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "degree_days"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    actual = pivot[lear.TARGET].to_numpy()
    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), degree_days=("degree_days", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.degree_days.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.degree_days.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_degree_days", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_degree_days", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_degree_days_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "108_degree_days_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "108_degree_days_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
