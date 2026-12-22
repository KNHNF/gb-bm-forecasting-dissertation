"""Test daily reanalysis temperature as a separate NESO feature sensitivity."""

import importlib.util
import json
import os
from pathlib import Path
from urllib.parse import urlencode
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


def fetch_temperature(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    params = {
        "latitude": 52.5,
        "longitude": -1.9,
        "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(),
        "daily": "temperature_2m_mean",
        "timezone": "Europe/London",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode(params)
    supplied = os.environ.get("TEMPERATURE_SOURCE_JSON")
    if supplied:
        payload = json.loads(supplied)
    else:
        with urlopen(url, timeout=60) as response:
            payload = json.load(response)
    daily = payload.get("daily", {})
    frame = pd.DataFrame({"date": daily.get("time", []), "temperature_2m_mean_c": daily.get("temperature_2m_mean", [])})
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.empty or frame["temperature_2m_mean_c"].isna().any():
        raise ValueError("Open-Meteo returned missing daily temperature values.")
    return frame


def evaluate(data: pd.DataFrame, daily_model) -> pd.DataFrame:
    columns = daily_model.FEATURE_COLUMNS
    candidate_columns = columns + ["temperature_2m_mean_c"]
    rows = []
    for _, row in data.iloc[-HOLDOUT_DAYS:].iterrows():
        train = data.loc[data["date"] < row["date"]].tail(daily_model.CALIBRATION_ROWS)
        target = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        for name, features in (("baseline", columns), ("temperature", candidate_columns)):
            model = XGBRegressor(**daily_model.XGB_PARAMS)
            model.fit(train[features].to_numpy(dtype=float), target)
            prediction = model.predict(row[features].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append({"date": row["date"], "actual": row["neso_daily_cost_gbp"], "model": name, "prediction": prediction})
    return pd.DataFrame(rows)


def main() -> None:
    daily_model = load_module("19_neso_daily_models.py", "daily_model")
    lear = load_module("05_lear_baseline.py", "lear")
    base = pd.read_parquet(PROC / "neso_daily_features.parquet")
    usable = base.loc[base["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    start = usable["date"].min()
    temperature = fetch_temperature(start, usable["date"].max())
    data = usable.merge(temperature, on="date", how="inner").dropna().sort_values("date").reset_index(drop=True)
    if len(data) != len(usable) or data.iloc[-HOLDOUT_DAYS:]["date"].tolist() != usable.iloc[-HOLDOUT_DAYS:]["date"].tolist():
        raise ValueError("Temperature coverage changed the fixed NESO holdout.")
    predictions = evaluate(data, daily_model)
    metrics = (predictions.assign(absolute_error=lambda x: (x.actual - x.prediction).abs(), squared_error=lambda x: (x.actual - x.prediction) ** 2).groupby("model", as_index=False).agg(mae_gbp_per_day=("absolute_error", "mean"), rmse_gbp_per_day=("squared_error", lambda x: float(np.sqrt(x.mean()))), n_days=("date", "nunique")))
    metrics.to_csv(RESULTS / "50_temperature_sensitivity_metrics.csv", index=False)
    pivot = predictions.pivot(index="date", columns="model", values=["actual", "prediction"])
    actual = pivot[("actual", "baseline")].to_numpy(dtype=float)
    dm, p_value, difference = lear.diebold_mariano(actual - pivot[("prediction", "baseline")].to_numpy(dtype=float), actual - pivot[("prediction", "temperature")].to_numpy(dtype=float), h=1)
    pd.DataFrame([{"comparison": "baseline_vs_temperature", "dm_statistic": dm, "p_value": p_value, "mean_absolute_loss_difference_gbp_per_day": difference, "n_days": len(actual), "newey_west_horizon": 1}]).to_csv(RESULTS / "50_temperature_sensitivity_dm.csv", index=False)
    lookup = metrics.set_index("model")
    summary = (f"Daily mean 2 m temperature from Open-Meteo ERA5 reanalysis at 52.5N, 1.9W covered all {HOLDOUT_DAYS} fixed NESO holdout dates. Baseline MAE and RMSE were GBP {lookup.loc['baseline', 'mae_gbp_per_day']:,.0f} and GBP {lookup.loc['baseline', 'rmse_gbp_per_day']:,.0f} per day; the temperature arm recorded GBP {lookup.loc['temperature', 'mae_gbp_per_day']:,.0f} and GBP {lookup.loc['temperature', 'rmse_gbp_per_day']:,.0f}. The daily DM statistic was {dm:.4f} with p={p_value:.4g}. This is realised reanalysis rather than a historic day-ahead weather forecast, so it is a diagnostic sensitivity only, not operational forecast evidence.")
    (RESULTS / "50_temperature_sensitivity_summary.md").write_text(summary + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
