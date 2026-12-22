"""Thermal-constraint h=48 sensitivity using the Granger-significant lags
(2-6 days) found in src/96, instead of lag1d/lag7d tested in src/88
(which found lag1 specifically carries no predictive value). A genuine
follow-up test of a specific lead the Granger test opened, not a repeat.

Same-day and lag1d remain excluded per the existing admissibility
reasoning (04_build_features.py::merge_thermal_constraint docstring):
same-day is an outcome not a forecast; lag1d was directly Granger-tested
as not significant (src/96, F=1.11, p=0.292) and confirmed not useful as
a model feature (src/88, DM not significant).
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "constraint_breakdown" / "constraint_breakdown_2017-2027.csv"
RESULTS = ROOT / "results"

GRANGER_LAGS = [2, 3, 4, 5, 6]
TC_FEATURES = [f"thermal_constraint_cost_lag{d}d" for d in GRANGER_LAGS]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_lagged() -> pd.DataFrame:
    tc = pd.read_csv(RAW)
    tc = tc[["Date", "Thermal constraints cost"]].rename(
        columns={"Date": "settlementDate", "Thermal constraints cost": "thermal_constraint_cost"})
    tc["settlementDate"] = pd.to_datetime(tc["settlementDate"], format="mixed")
    tc = tc.sort_values("settlementDate").drop_duplicates(subset=["settlementDate"])

    frames = []
    for d in GRANGER_LAGS:
        lagged = tc.copy()
        lagged["settlementDate"] = lagged["settlementDate"] + pd.Timedelta(days=d)
        lagged = lagged.rename(columns={"thermal_constraint_cost": f"thermal_constraint_cost_lag{d}d"})
        frames.append(lagged.set_index("settlementDate"))
    return pd.concat(frames, axis=1).reset_index()


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    tc = build_lagged()

    df = base.merge(tc, on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df.drop(columns=TC_FEATURES), 48)
    df = df.dropna(subset=baseline_features + TC_FEATURES + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]).reset_index(drop=True)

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
        for name, features in (("baseline", baseline_features), ("thermal_granger", baseline_features + TC_FEATURES)):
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
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), thermal_granger=("thermal_granger", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "thermal_granger"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), thermal_granger=("thermal_granger", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.thermal_granger.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.thermal_granger.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_thermal_granger", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_thermal_granger", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_thermal_granger_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "97_thermal_granger_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "97_thermal_granger_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
