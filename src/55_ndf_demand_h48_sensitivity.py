"""Test archived day-ahead NDF demand in a separate h=48 sensitivity.

The comparison holds the existing DISEBSP proxy target, h=48 feature rule,
fixed XGBoost parameters, rolling 730-day calibration window and final
two-year evaluation period constant.  The only change is the addition of
Elexon NDF demand forecasts published before the local start of delivery.
It is a matched-sample extension and does not overwrite headline outputs.
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_matched_data(lear) -> pd.DataFrame:
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    ndf = pd.read_csv(PROC / "ndf_day_ahead_demand.csv")
    ndf["settlementDate"] = pd.to_datetime(ndf["settlementDate"])
    ndf = ndf[["settlementDate", "settlementPeriod", "ndf_demand_mw"]]

    merged = base.merge(ndf, on=["settlementDate", "settlementPeriod"], how="inner")
    base_features = lear.admissible_features(merged, horizon=48)
    required = base_features + ["ndf_demand_mw", lear.TARGET]
    merged = merged.dropna(subset=required).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)
    if merged.empty:
        raise ValueError("No matched rows after joining NDF demand forecasts.")
    if merged.duplicated(["settlementDate", "settlementPeriod"]).any():
        raise ValueError("NDF join produced duplicate settlement-period keys.")
    return merged


def run_models(df: pd.DataFrame, lear, xgb, max_days: int | None) -> pd.DataFrame:
    base_features = lear.admissible_features(df, horizon=48)
    feature_sets = {
        "baseline": base_features,
        "ndf_demand": base_features + ["ndf_demand_mw"],
    }
    dates = df["settlementDate"].sort_values().unique()
    test_start = dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)
    test_dates = dates[dates > test_start]
    if max_days is not None:
        test_dates = test_dates[:max_days]
    if not len(test_dates):
        raise ValueError("No test dates selected.")

    print(f"Matched rows: {len(df):,}; dates: {dates[0].date()} to {dates[-1].date()}")
    print(f"h=48 test: {test_dates[0].date()} to {test_dates[-1].date()} ({len(test_dates)} days)")
    print(f"Features: baseline={len(base_features)}, NDF arm={len(base_features) + 1}")
    rows = []
    started = time.time()
    for i, day in enumerate(test_dates):
        train_start = day - pd.Timedelta(days=lear.CALIB_DAYS)
        train = df[(df["settlementDate"] >= train_start) & (df["settlementDate"] < day)]
        test = df[df["settlementDate"] == day]
        if len(train) < 1_000 or test.empty:
            continue
        for name, features in feature_sets.items():
            model = XGBRegressor(**xgb.XGB_PARAMS)
            model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())
            forecast = model.predict(test[features].to_numpy())
            output = test[["settlementDate", "settlementPeriod", lear.TARGET]].copy()
            output["model"] = name
            output["prediction"] = forecast
            rows.append(output)
        if (i + 1) % 25 == 0:
            seconds_per_day = (time.time() - started) / (i + 1)
            remaining = seconds_per_day * (len(test_dates) - i - 1) / 60
            print(f"  {i + 1}/{len(test_dates)} days ({seconds_per_day:.2f} s/day, ~{remaining:.0f} min left)", flush=True)
    return pd.concat(rows, ignore_index=True)


def score(predictions: pd.DataFrame, lear) -> tuple[pd.DataFrame, pd.DataFrame]:
    pivot = predictions.pivot(
        index=["settlementDate", "settlementPeriod", lear.TARGET],
        columns="model", values="prediction"
    ).reset_index()
    if pivot[["baseline", "ndf_demand"]].isna().any().any():
        raise ValueError("One model arm is missing predictions on the matched sample.")
    actual = pivot[lear.TARGET].to_numpy()
    errors = {name: actual - pivot[name].to_numpy() for name in ("baseline", "ndf_demand")}
    rows = []
    for name, err in errors.items():
        rows.append({"level": "per_SP", "model": name, "MAE": np.mean(np.abs(err)),
                     "RMSE": np.sqrt(np.mean(err ** 2)), "n": len(err)})
    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), ndf_demand=("ndf_demand", "sum")
    )
    for name in ("baseline", "ndf_demand"):
        err = daily["actual"].to_numpy() - daily[name].to_numpy()
        rows.append({"level": "per_day", "model": name, "MAE": np.mean(np.abs(err)),
                     "RMSE": np.sqrt(np.mean(err ** 2)), "n": len(err)})
    dm_sp, p_sp, diff_sp = lear.diebold_mariano(errors["baseline"], errors["ndf_demand"], h=48)
    daily_baseline_error = daily["actual"].to_numpy() - daily["baseline"].to_numpy()
    daily_ndf_error = daily["actual"].to_numpy() - daily["ndf_demand"].to_numpy()
    dm_day, p_day, diff_day = lear.diebold_mariano(daily_baseline_error, daily_ndf_error, h=1)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_ndf_demand", "dm_statistic": dm_sp,
         "p_value": p_sp, "mean_absolute_loss_difference": diff_sp, "n": len(actual), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_ndf_demand", "dm_statistic": dm_day,
         "p_value": p_day, "mean_absolute_loss_difference": diff_day, "n": len(daily), "newey_west_horizon": 1},
    ])
    return pd.DataFrame(rows), dm


def main(max_days: int | None) -> None:
    lear = load_module("05_lear_baseline.py", "lear_baseline")
    xgb = load_module("06_xgboost_model.py", "xgb_model")
    data = load_matched_data(lear)
    predictions = run_models(data, lear, xgb, max_days)
    predictions = predictions.merge(
        lear.add_benchmarks(
            data[["settlementDate", "settlementPeriod", lear.TARGET]], data
        )[["settlementDate", "settlementPeriod", "bench_lag48"]],
        on=["settlementDate", "settlementPeriod"], how="left"
    )
    metrics, dm = score(predictions, lear)
    tag = "smoke" if max_days is not None else "full"
    predictions.to_parquet(PROC / f"predictions_ndf_demand_h48_{tag}.parquet", index=False)
    metrics.to_csv(RESULTS / f"55_ndf_demand_h48_{tag}_metrics.csv", index=False)
    dm.to_csv(RESULTS / f"55_ndf_demand_h48_{tag}_dm.csv", index=False)
    if max_days is None:
        lookup = metrics.set_index(["level", "model"])
        daily_baseline = lookup.loc[("per_day", "baseline")]
        daily_ndf = lookup.loc[("per_day", "ndf_demand")]
        daily_dm = dm.loc[dm["level"] == "per_day"].iloc[0]
        summary = (
            "This separate matched-sample h=48 sensitivity adds archived Elexon NDF "
            "demand forecasts, published before local delivery-day midnight, to the fixed "
            "DISEBSP XGBoost baseline. On the 679-day final-two-year sample, daily MAE "
            f"changed from GBP {daily_baseline['MAE']:,.0f} to GBP {daily_ndf['MAE']:,.0f} "
            f"(difference GBP {daily_baseline['MAE'] - daily_ndf['MAE']:,.0f}). "
            f"The daily Diebold-Mariano statistic was {daily_dm['dm_statistic']:.3f}, "
            f"p={daily_dm['p_value']:.3f}. This does not replace the headline comparison.\n"
        )
        (RESULTS / "55_ndf_demand_h48_full_summary.md").write_text(summary, encoding="utf-8")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
    print(dm.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-days", type=int, default=None)
    arguments = parser.parse_args()
    main(arguments.max_days)
