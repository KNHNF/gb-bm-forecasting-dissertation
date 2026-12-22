"""Test day-ahead planned REMIT unavailability notices as a NESO sensitivity."""

import importlib.util
import json
import os
from pathlib import Path
import sys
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


def fetch_remit_published(start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    messages = []
    block_start = start.normalize()
    while block_start < end:
        block_end = min(block_start + pd.Timedelta(days=1), end)
        params = {
            "publishDateTimeFrom": block_start.strftime("%Y-%m-%dT00:00:00Z"),
            "publishDateTimeTo": (block_end + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
        }
        url = "https://data.elexon.co.uk/bmrs/api/v1/datasets/REMIT?" + urlencode(params)
        with urlopen(url, timeout=90) as response:
            payload = json.load(response)
        batch = payload.get("data", [])
        if not isinstance(batch, list):
            raise ValueError("Elexon REMIT returned no message list.")
        messages.extend(batch)
        block_start = block_end
    return messages


def build_feature(dates: pd.Series) -> pd.DataFrame:
    earliest_publish = dates.min() - pd.Timedelta(days=1)
    latest_publish = dates.max() - pd.Timedelta(days=1)
    if os.environ.get("REMIT_SOURCE_STDIN") == "1":
        messages = json.load(sys.stdin)
    else:
        messages = fetch_remit_published(earliest_publish, latest_publish)
    daily = pd.DataFrame({"date": pd.to_datetime(dates).drop_duplicates().sort_values()})
    daily["remit_day_ahead_planned_unavailable_mw"] = 0.0
    active_messages = 0
    for message in messages:
        if message.get("messageType") != "UnavailabilitiesOfElectricityFacilities":
            continue
        if message.get("unavailabilityType") != "Planned":
            continue
        if str(message.get("eventType", "")).lower() != "production unavailability":
            continue
        if str(message.get("eventStatus", "")).lower() != "active":
            continue
        publish = pd.to_datetime(message.get("publishTime"), utc=True, errors="coerce")
        event_start = pd.to_datetime(message.get("eventStartTime"), utc=True, errors="coerce")
        event_end = pd.to_datetime(message.get("eventEndTime"), utc=True, errors="coerce")
        capacity = pd.to_numeric(message.get("unavailableCapacity"), errors="coerce")
        if pd.isna(publish) or pd.isna(event_start) or pd.isna(event_end) or pd.isna(capacity):
            continue
        target_date = publish.tz_convert(None).normalize() + pd.Timedelta(days=1)
        target_end = target_date + pd.Timedelta(days=1)
        if event_start.tz_convert(None) < target_end and event_end.tz_convert(None) > target_date:
            mask = daily["date"] == target_date
            if mask.any():
                daily.loc[mask, "remit_day_ahead_planned_unavailable_mw"] += float(capacity)
                active_messages += 1
    if active_messages == 0:
        raise ValueError("No active planned production-unavailability notices intersected the next day.")
    return daily


def evaluate(data: pd.DataFrame, daily_model) -> pd.DataFrame:
    baseline = daily_model.FEATURE_COLUMNS
    candidate = baseline + ["remit_day_ahead_planned_unavailable_mw"]
    rows = []
    for _, row in data.iloc[-HOLDOUT_DAYS:].iterrows():
        train = data.loc[data["date"] < row["date"]].tail(daily_model.CALIBRATION_ROWS)
        target = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        for name, columns in (("baseline", baseline), ("remit_planned_unavailability", candidate)):
            model = XGBRegressor(**daily_model.XGB_PARAMS)
            model.fit(train[columns].to_numpy(dtype=float), target)
            prediction = model.predict(row[columns].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append({"date": row["date"], "actual": row["neso_daily_cost_gbp"], "model": name, "prediction": prediction})
    return pd.DataFrame(rows)


def main() -> None:
    daily_model = load_module("19_neso_daily_models.py", "daily_model")
    lear = load_module("05_lear_baseline.py", "lear")
    base = pd.read_parquet(PROC / "neso_daily_features.parquet").loc[lambda x: x["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    data = base.iloc[-(HOLDOUT_DAYS + daily_model.CALIBRATION_ROWS):].copy()
    if len(data) != HOLDOUT_DAYS + daily_model.CALIBRATION_ROWS:
        raise ValueError("The REMIT sensitivity requires 730 calibration rows and 365 holdout rows.")
    feature = build_feature(data["date"])
    data = data.merge(feature, on="date", how="left")
    if data["remit_day_ahead_planned_unavailable_mw"].isna().any():
        raise ValueError("REMIT daily feature did not cover every fixed NESO date.")
    predictions = evaluate(data, daily_model)
    metrics = (predictions.assign(absolute_error=lambda x: (x.actual - x.prediction).abs(), squared_error=lambda x: (x.actual - x.prediction) ** 2).groupby("model", as_index=False).agg(mae_gbp_per_day=("absolute_error", "mean"), rmse_gbp_per_day=("squared_error", lambda x: float(np.sqrt(x.mean()))), n_days=("date", "nunique")))
    metrics.to_csv(RESULTS / "53_margin_remit_sensitivity_metrics.csv", index=False)
    pivot = predictions.pivot(index="date", columns="model", values=["actual", "prediction"])
    actual = pivot[("actual", "baseline")].to_numpy(dtype=float)
    dm, p_value, difference = lear.diebold_mariano(actual - pivot[("prediction", "baseline")].to_numpy(dtype=float), actual - pivot[("prediction", "remit_planned_unavailability")].to_numpy(dtype=float), h=1)
    pd.DataFrame([{"comparison": "baseline_vs_remit_planned_unavailability", "dm_statistic": dm, "p_value": p_value, "mean_absolute_loss_difference_gbp_per_day": difference, "n_days": len(actual), "newey_west_horizon": 1}]).to_csv(RESULTS / "53_margin_remit_sensitivity_dm.csv", index=False)
    lookup = metrics.set_index("model")
    nonzero = int((data["remit_day_ahead_planned_unavailable_mw"] > 0).sum())
    summary = (f"The Elexon REMIT dataset supplied planned production-unavailability messages with publication, event and unavailable-capacity fields. The candidate feature is the MW in active planned notices published during the preceding UTC day whose event overlaps the target day, so it excludes later revisions and earlier notices. It was non-zero on {nonzero} of {len(data)} usable dates. Baseline MAE and RMSE were GBP {lookup.loc['baseline', 'mae_gbp_per_day']:,.0f} and GBP {lookup.loc['baseline', 'rmse_gbp_per_day']:,.0f} per day; the REMIT arm recorded GBP {lookup.loc['remit_planned_unavailability', 'mae_gbp_per_day']:,.0f} and GBP {lookup.loc['remit_planned_unavailability', 'rmse_gbp_per_day']:,.0f}. The daily DM statistic was {dm:.4f} with p={p_value:.4g}. No Electricity Margin Notice field was added because a documented historical margin-notice endpoint with validated publication-time coverage was not identified.")
    (RESULTS / "53_margin_remit_sensitivity_summary.md").write_text(summary + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
