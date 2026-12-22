"""Cumulative installed wind capacity h=48 sensitivity (item #103 on the
vault's refreshed candidate list). Deliberately NOT tested via a naive
same-sample correlation: the capacity series and the target are both
non-stationary, trending series (capacity roughly doubled 2019-2026,
the target's own level has also risen), so a raw correlation would be
spuriously high almost regardless of any real relationship, a classic
spurious-regression trap. The only honest test is whether adding this
feature improves genuinely held-out rolling-window forecast accuracy,
the same discipline as every other sensitivity tonight.

This is structurally different from the calendar features already in
the model (month/day_of_week/season are cyclical, repeat every
period): cumulative capacity is a slow, monotonic secular trend the
model's existing admissible features cannot represent at all.

Admissibility: lagged 90 days (conservative; project commissioning
dates are public knowledge well before they occur), well clear of any
same-day leakage concern.

Inputs:  data/processed/features.parquet, data/processed/cumulative_wind_capacity_daily.csv
Outputs: results/115_capacity_growth_h48_full_{metrics,dm}.csv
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

CAPACITY_FEATURES = ["total_wind_capacity_d90"]
LAG_DAYS = 90


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_lagged_capacity() -> pd.DataFrame:
    cap = pd.read_csv(PROC / "cumulative_wind_capacity_daily.csv")
    cap["date"] = pd.to_datetime(cap["date"])
    cap = cap[["date", "total_wind_capacity_mw"]].copy()
    cap["date"] += pd.Timedelta(days=LAG_DAYS)
    return cap.rename(columns={"date": "settlementDate", "total_wind_capacity_mw": "total_wind_capacity_d90"})


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    cap = build_lagged_capacity()

    df = base.merge(cap, on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + CAPACITY_FEATURES + [lear.TARGET]).sort_values(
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
        for name, features in (("baseline", baseline_features), ("capacity", baseline_features + CAPACITY_FEATURES)):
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
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), capacity=("capacity", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "capacity"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    actual = pivot[lear.TARGET].to_numpy()
    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), capacity=("capacity", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.capacity.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.capacity.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_capacity", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_capacity", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_capacity_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "115_capacity_growth_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "115_capacity_growth_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
