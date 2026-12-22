"""Separate matched h=48 XGBoost sensitivity for archived FOU2T14D availability."""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    availability = pd.read_parquet(PROC / "fou2t14d_day_ahead_london.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    availability["settlementDate"] = pd.to_datetime(availability["settlementDate"])
    availability_features = [column for column in availability if column.startswith("avail_")]
    df = base.merge(availability[["settlementDate"] + availability_features], on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + availability_features + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)
    if df.duplicated(["settlementDate", "settlementPeriod"]).any():
        raise ValueError("Availability merge produced duplicate settlement-period keys.")
    dates = df.settlementDate.sort_values().unique()
    test_dates = dates[dates > dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)]
    outputs = []
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        train = df[(df.settlementDate >= day - pd.Timedelta(days=lear.CALIB_DAYS)) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if len(train) < 1000 or test.empty:
            continue
        for name, features in (("baseline", baseline_features), ("availability", baseline_features + availability_features)):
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
    pivot = predictions.pivot(index=["settlementDate", "settlementPeriod", lear.TARGET], columns="model", values="prediction").reset_index()
    actual = pivot[lear.TARGET].to_numpy()
    rows = []
    for level, frame, target in (("per_SP", pivot, lear.TARGET), ("per_day", pivot.groupby("settlementDate").agg(actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), availability=("availability", "sum")).reset_index(), "actual")):
        y = frame[target].to_numpy()
        for name in ("baseline", "availability"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})
    daily = pivot.groupby("settlementDate").agg(actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), availability=("availability", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.availability.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(), daily.actual.to_numpy() - daily.availability.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_availability", "dm_statistic": dm_sp[0], "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_availability", "dm_statistic": dm_day[0], "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_fou2t14d_availability_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "57_fou2t14d_availability_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "57_fou2t14d_availability_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
