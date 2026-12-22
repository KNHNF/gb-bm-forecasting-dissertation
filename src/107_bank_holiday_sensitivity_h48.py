"""Bank holiday calendar as an explicit h=48 sensitivity (item D35 on the
vault's candidate list): currently only implicit via day_of_week/
is_weekend, never explicitly tested. UK bank holidays shift demand and
generation patterns in a way ordinary calendar dummies cannot capture
(a Monday bank holiday behaves like a weekend, not a normal Monday).

Uses the `holidays` library (standard, maintained, not hand-coded dates),
per the research-rigor skill's own preference for a library
implementation. Fully admissible: the UK bank holiday calendar for any
future date is known years in advance by statute/announcement, no
same-day-leakage concern at all, unlike every other sensitivity tested
tonight.
"""

import importlib.util
import time
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

HOLIDAY_FEATURES = ["is_bank_holiday"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_bank_holiday_flag(base: pd.DataFrame) -> pd.DataFrame:
    years = range(base["settlementDate"].dt.year.min(), base["settlementDate"].dt.year.max() + 2)
    uk_holidays = holidays.UnitedKingdom(years=years)
    dates = base["settlementDate"].dt.normalize().unique()
    out = pd.DataFrame({"settlementDate": dates})
    out["is_bank_holiday"] = out["settlementDate"].isin(uk_holidays).astype(int)
    return out


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    holiday_flags = build_bank_holiday_flag(base)

    n_holidays = holiday_flags["is_bank_holiday"].sum()
    print(f"Built {n_holidays} bank-holiday-flagged days, "
          f"{holiday_flags['settlementDate'].min().date()} to {holiday_flags['settlementDate'].max().date()}")

    df = base.merge(holiday_flags, on="settlementDate", how="left")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + HOLIDAY_FEATURES + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)

    print(f"Matched sample: {len(df):,} SP rows, {df['settlementDate'].nunique():,} days, "
          f"{df['settlementDate'].min().date()} to {df['settlementDate'].max().date()}")

    dates = df.settlementDate.sort_values().unique()
    test_dates = dates[dates > dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)]
    n_test_holidays = df.loc[df.settlementDate.isin(test_dates), "is_bank_holiday"].groupby(
        df.loc[df.settlementDate.isin(test_dates), "settlementDate"]).first().sum()
    print(f"Test window contains {int(n_test_holidays)} bank-holiday days out of "
          f"{len(test_dates)} total test days")

    outputs = []
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        train = df[(df.settlementDate >= day - pd.Timedelta(days=lear.CALIB_DAYS)) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if len(train) < 1000 or test.empty:
            continue
        for name, features in (("baseline", baseline_features), ("holiday", baseline_features + HOLIDAY_FEATURES)):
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
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), holiday=("holiday", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "holiday"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    actual = pivot[lear.TARGET].to_numpy()
    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), holiday=("holiday", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.holiday.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.holiday.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_holiday", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_holiday", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_bank_holiday_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "107_bank_holiday_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "107_bank_holiday_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
