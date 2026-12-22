"""Development-only h=48 sensitivity for historic demand and wind forecasts.

This is a matched-sample experiment. It compares the existing admissible
XGBoost baseline with day-ahead Elexon NDF demand and NESO daily mean wind
forecasts. It does not change headline model outputs. By default it uses the
development validation window; the later final holdout needs an explicit flag.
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
KEYS = ["settlementDate", "settlementPeriod"]


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_matched_data(lear, contract) -> pd.DataFrame:
    """Join only timestamp-audited demand and wind forecast features."""
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    contract.assert_unique_keys(base, KEYS, "base feature table")

    demand = pd.read_csv(PROC / "ndf_day_ahead_demand.csv")
    demand["settlementDate"] = pd.to_datetime(demand["settlementDate"])
    contract.assert_unique_keys(demand, KEYS, "Elexon NDF demand")
    contract.assert_ex_ante(demand, "settlementDate", "publishTime_used", "Elexon NDF demand")
    demand = demand[KEYS + ["ndf_demand_mw"]]

    wind = pd.read_parquet(PROC / "neso_day_ahead_wind_ex_ante.parquet")
    wind = wind.rename(columns={"date": "settlementDate"})
    wind["settlementDate"] = pd.to_datetime(wind["settlementDate"])
    contract.assert_unique_keys(wind, ["settlementDate"], "NESO day-ahead wind")
    contract.assert_ex_ante(
        wind, "settlementDate", "forecast_timestamp_used", "NESO day-ahead wind"
    )
    wind = wind[["settlementDate", "wind_forecast_mean_mw"]]

    matched = base.merge(demand, on=KEYS, how="inner").merge(
        wind, on="settlementDate", how="inner", validate="many_to_one"
    )
    base_features = lear.admissible_features(matched, horizon=48)
    required = base_features + ["ndf_demand_mw", "wind_forecast_mean_mw", lear.TARGET]
    matched = matched.dropna(subset=required).sort_values(KEYS).reset_index(drop=True)
    contract.assert_unique_keys(matched, KEYS, "matched feature table")
    if matched.empty:
        raise ValueError("No rows remain after matching forecast features.")
    return matched


def run_models(df: pd.DataFrame, lear, xgb, contract, stage: str,
               max_days: int | None) -> pd.DataFrame:
    base_features = lear.admissible_features(df, horizon=48)
    feature_sets = {
        "baseline": base_features,
        "demand": base_features + ["ndf_demand_mw"],
        "wind": base_features + ["wind_forecast_mean_mw"],
        "demand_wind": base_features + ["ndf_demand_mw", "wind_forecast_mean_mw"],
    }
    dates = pd.DatetimeIndex(df["settlementDate"].unique()).sort_values()
    test_dates = contract.split_dates(dates, stage)
    if max_days is not None:
        test_dates = test_dates[:max_days]

    print(f"Matched rows: {len(df):,}; dates: {dates[0].date()} to {dates[-1].date()}")
    print(f"Stage: {stage}; evaluation: {test_dates[0].date()} to {test_dates[-1].date()} ({len(test_dates)} dates)")
    print(f"Features: baseline={len(base_features)}, demand={len(base_features) + 1}, wind={len(base_features) + 1}, demand_wind={len(base_features) + 2}")

    outputs = []
    started = time.time()
    for i, day in enumerate(test_dates):
        train_start = day - pd.Timedelta(days=contract.CALIBRATION_DAYS)
        train = df[(df["settlementDate"] >= train_start) & (df["settlementDate"] < day)]
        test = df[df["settlementDate"] == day]
        if len(train) < 1_000 or test.empty:
            continue
        for name, features in feature_sets.items():
            model = XGBRegressor(**xgb.XGB_PARAMS)
            model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())
            output = test[KEYS + [lear.TARGET]].copy()
            output["model"] = name
            output["prediction"] = model.predict(test[features].to_numpy())
            outputs.append(output)
        if (i + 1) % 25 == 0:
            rate = (time.time() - started) / (i + 1)
            remain = rate * (len(test_dates) - i - 1) / 60
            print(f"  {i + 1}/{len(test_dates)} dates ({rate:.2f} s/date, ~{remain:.0f} min left)", flush=True)
    if not outputs:
        raise ValueError("No forecasts were produced.")
    return pd.concat(outputs, ignore_index=True)


def score(predictions: pd.DataFrame, lear) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = ["baseline", "demand", "wind", "demand_wind"]
    pivot = predictions.pivot(index=KEYS + [lear.TARGET], columns="model", values="prediction").reset_index()
    if pivot[models].isna().any().any():
        raise ValueError("A model arm is missing predictions on the matched sample.")
    actual = pivot[lear.TARGET].to_numpy()
    rows = []
    errors = {}
    for name in models:
        errors[name] = actual - pivot[name].to_numpy()
        rows.append({"level": "per_SP", "model": name, "MAE": np.mean(np.abs(errors[name])), "RMSE": np.sqrt(np.mean(errors[name] ** 2)), "n": len(actual)})
    daily = pivot.groupby("settlementDate").agg(**{lear.TARGET: (lear.TARGET, "sum")}, **{name: (name, "sum") for name in models})
    daily_errors = {}
    for name in models:
        daily_errors[name] = daily[lear.TARGET].to_numpy() - daily[name].to_numpy()
        rows.append({"level": "per_day", "model": name, "MAE": np.mean(np.abs(daily_errors[name])), "RMSE": np.sqrt(np.mean(daily_errors[name] ** 2)), "n": len(daily)})
    dm_rows = []
    for name in models[1:]:
        for level, first, second, horizon in [
            ("per_SP", errors["baseline"], errors[name], 48),
            ("per_day", daily_errors["baseline"], daily_errors[name], 1),
        ]:
            stat, p_value, difference = lear.diebold_mariano(first, second, h=horizon)
            dm_rows.append({"level": level, "comparison": f"baseline_vs_{name}", "dm_statistic": stat, "p_value": p_value, "mean_absolute_loss_difference": difference, "n": len(first), "newey_west_horizon": horizon})
    return pd.DataFrame(rows), pd.DataFrame(dm_rows)


def main(stage: str, max_days: int | None) -> None:
    lear = load_module("05_lear_baseline.py", "lear_baseline")
    xgb = load_module("06_xgboost_model.py", "xgb_model")
    contract = load_module("126_operator_support_contract.py", "operator_support_contract")
    data = load_matched_data(lear, contract)
    predictions = run_models(data, lear, xgb, contract, stage, max_days)
    metrics, dm = score(predictions, lear)
    tag = f"{stage}_{'smoke' if max_days is not None else 'full'}"
    predictions.to_parquet(PROC / f"predictions_ex_ante_wind_demand_h48_{tag}.parquet", index=False)
    metrics.to_csv(RESULTS / f"127_ex_ante_wind_demand_h48_{tag}_metrics.csv", index=False)
    dm.to_csv(RESULTS / f"127_ex_ante_wind_demand_h48_{tag}_dm.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
    print(dm.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    parser.add_argument("--max-days", type=int, default=None)
    arguments = parser.parse_args()
    main(arguments.stage, arguments.max_days)
