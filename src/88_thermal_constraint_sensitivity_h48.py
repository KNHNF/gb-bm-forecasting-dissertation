"""Lagged thermal-constraint-cost h=48 sensitivity, the best-motivated
untested candidate as of tonight: same-day thermal constraint cost
correlates with the daily target at Pearson 0.673 (src/87), the strongest
and only growing correlation found this session, unlike temperature,
reserve, or seasonal, which were tested with no comparable correlation
evidence established first. Only the lag1d/lag7d columns
(04_build_features.py::merge_thermal_constraint) are used, never same-day
(inadmissible by construction, an outcome not a forecast).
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

TC_FEATURES = ["thermal_constraint_cost_lag1d", "thermal_constraint_cost_lag7d"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    df = pd.read_parquet(PROC / "features_sensitivity_thermal_constraint.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])

    # admissible_features() scans every "_lag" column and parses the suffix
    # as an integer SP-lag; thermal_constraint_cost_lag1d/lag7d are
    # calendar-day lags (suffix "1d"/"7d"), not SP lags, so compute the
    # baseline list from a view that excludes them (same fix as 85's
    # temperature columns, kept here instead of renaming since these
    # column names are already referenced by name in HANDOFF/evidence docs).
    baseline_features = lear.admissible_features(df.drop(columns=TC_FEATURES), 48)
    df = df.dropna(subset=baseline_features + TC_FEATURES + [lear.TARGET]).sort_values(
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
        for name, features in (("baseline", baseline_features), ("thermal", baseline_features + TC_FEATURES)):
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
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), thermal=("thermal", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "thermal"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), thermal=("thermal", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.thermal.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.thermal.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_thermal", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_thermal", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_thermal_constraint_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "88_thermal_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "88_thermal_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
