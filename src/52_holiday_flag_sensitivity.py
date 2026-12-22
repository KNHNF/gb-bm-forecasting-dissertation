"""Test England and Wales bank-holiday status as a NESO feature sensitivity."""

import importlib.util
import json
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HOLDOUT_DAYS = 365


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch_holidays() -> set[pd.Timestamp]:
    supplied = os.environ.get("HOLIDAY_SOURCE_JSON")
    if supplied:
        payload = json.loads(supplied)
    else:
        with urlopen("https://www.gov.uk/bank-holidays.json", timeout=60) as response:
            payload = json.load(response)
    events = payload.get("england-and-wales", {}).get("events", [])
    if not events:
        raise ValueError("The GOV.UK England and Wales bank-holiday feed was empty.")
    return set(pd.to_datetime([event["date"] for event in events]).normalize())


def evaluate(data: pd.DataFrame, daily_model) -> pd.DataFrame:
    baseline = daily_model.FEATURE_COLUMNS
    candidate = baseline + ["is_england_wales_bank_holiday"]
    rows = []
    for _, row in data.iloc[-HOLDOUT_DAYS:].iterrows():
        train = data.loc[data["date"] < row["date"]].tail(daily_model.CALIBRATION_ROWS)
        target = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        for name, columns in (("baseline", baseline), ("bank_holiday", candidate)):
            model = XGBRegressor(**daily_model.XGB_PARAMS)
            model.fit(train[columns].to_numpy(dtype=float), target)
            prediction = model.predict(row[columns].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append({"date": row["date"], "actual": row["neso_daily_cost_gbp"], "model": name, "prediction": prediction})
    return pd.DataFrame(rows)


def main() -> None:
    daily_model = load_module("19_neso_daily_models.py", "daily_model")
    lear = load_module("05_lear_baseline.py", "lear")
    data = pd.read_parquet(PROC / "neso_daily_features.parquet").loc[lambda x: x["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    holidays = fetch_holidays()
    data["is_england_wales_bank_holiday"] = data["date"].isin(holidays).astype(int)
    predictions = evaluate(data, daily_model)
    metrics = (predictions.assign(absolute_error=lambda x: (x.actual - x.prediction).abs(), squared_error=lambda x: (x.actual - x.prediction) ** 2).groupby("model", as_index=False).agg(mae_gbp_per_day=("absolute_error", "mean"), rmse_gbp_per_day=("squared_error", lambda x: float(np.sqrt(x.mean()))), n_days=("date", "nunique")))
    metrics.to_csv(RESULTS / "52_holiday_flag_sensitivity_metrics.csv", index=False)
    pivot = predictions.pivot(index="date", columns="model", values=["actual", "prediction"])
    actual = pivot[("actual", "baseline")].to_numpy(dtype=float)
    dm, p_value, difference = lear.diebold_mariano(actual - pivot[("prediction", "baseline")].to_numpy(dtype=float), actual - pivot[("prediction", "bank_holiday")].to_numpy(dtype=float), h=1)
    pd.DataFrame([{"comparison": "baseline_vs_bank_holiday", "dm_statistic": dm, "p_value": p_value, "mean_absolute_loss_difference_gbp_per_day": difference, "n_days": len(actual), "newey_west_horizon": 1}]).to_csv(RESULTS / "52_holiday_flag_sensitivity_dm.csv", index=False)
    lookup = metrics.set_index("model")
    summary = (f"The key-free GOV.UK England and Wales bank-holiday feed provided a deterministic binary flag for all {HOLDOUT_DAYS} fixed NESO holdout dates. Baseline MAE and RMSE were GBP {lookup.loc['baseline', 'mae_gbp_per_day']:,.0f} and GBP {lookup.loc['baseline', 'rmse_gbp_per_day']:,.0f} per day; the bank-holiday arm recorded GBP {lookup.loc['bank_holiday', 'mae_gbp_per_day']:,.0f} and GBP {lookup.loc['bank_holiday', 'rmse_gbp_per_day']:,.0f}. The daily DM statistic was {dm:.4f} with p={p_value:.4g}. School holidays were not added because there is no single official GB-wide school-holiday calendar; the tested feature is bank holidays only.")
    (RESULTS / "52_holiday_flag_sensitivity_summary.md").write_text(summary + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
