"""One pre-specified development-only value test for daily OPMR features."""
from __future__ import annotations

import importlib.util
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CALIBRATION_DAYS = 180
HOLDOUT_DAYS = 365
OPMR_SOURCE_COLUMNS = [
    "Peak Demand Forecast",
    "Generator Availability",
    "Generation Availability Margin",
    "OPMR total",
    "National Surplus ",
    "Minimum Demand Forecast",
]
OPMR_COLUMNS = [
    "opmr_peak_demand_forecast_mw",
    "opmr_generator_availability_mw",
    "opmr_generation_availability_margin_mw",
    "opmr_total_mw",
    "opmr_national_surplus_mw",
    "opmr_minimum_demand_forecast_mw",
]


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def prepare_development(base: pd.DataFrame, opmr: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Join only the pre-selected OPMR records, excluding the fixed holdout."""
    base = base.copy()
    opmr = opmr.copy()
    base["date"] = pd.to_datetime(base["date"])
    opmr["Date"] = pd.to_datetime(opmr["Date"])
    official = base.loc[base["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    holdout_start = official.iloc[-HOLDOUT_DAYS]["date"]
    opmr = opmr.rename(columns=dict(zip(OPMR_SOURCE_COLUMNS, OPMR_COLUMNS)))
    for column in OPMR_COLUMNS:
        opmr[column] = pd.to_numeric(opmr[column], errors="coerce")
    matched = base.merge(opmr[["Date", *OPMR_COLUMNS]], left_on="date", right_on="Date", how="inner")
    daily = load_module("19_neso_daily_models.py", "daily_models")
    required = [*daily.FEATURE_COLUMNS, *OPMR_COLUMNS, "neso_daily_cost_gbp"]
    development = matched.loc[matched["date"] < holdout_start].dropna(subset=required).sort_values("date").reset_index(drop=True)
    if development["date"].duplicated().any():
        raise ValueError("OPMR join produced duplicate delivery dates")
    if len(development) <= CALIBRATION_DAYS:
        raise ValueError("insufficient development rows for OPMR rolling calibration")
    if development["date"].max() >= holdout_start:
        raise ValueError("OPMR development data overlaps the fixed final holdout")
    return development, holdout_start


def run(data: pd.DataFrame) -> pd.DataFrame:
    daily = load_module("19_neso_daily_models.py", "daily_models")
    feature_sets = {
        "baseline": daily.FEATURE_COLUMNS,
        "opmr": [*daily.FEATURE_COLUMNS, *OPMR_COLUMNS],
    }
    rows = []
    for position in range(CALIBRATION_DAYS, len(data)):
        train = data.iloc[position - CALIBRATION_DAYS:position]
        test = data.iloc[position]
        for model_name, columns in feature_sets.items():
            model = XGBRegressor(**daily.XGB_PARAMS)
            model.fit(train[columns].to_numpy(dtype=float), train["neso_daily_cost_gbp"].to_numpy(dtype=float))
            prediction = model.predict(test[columns].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append({
                "date": test["date"],
                "actual": test["neso_daily_cost_gbp"],
                "model": model_name,
                "prediction": prediction,
            })
    return pd.DataFrame(rows)


def score(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = load_module("19_neso_daily_models.py", "daily_models")
    lear = load_module("05_lear_baseline.py", "lear")
    wide = predictions.pivot(index=["date", "actual"], columns="model", values="prediction").reset_index()
    actual = wide["actual"].to_numpy(dtype=float)
    baseline = wide["baseline"].to_numpy(dtype=float)
    candidate = wide["opmr"].to_numpy(dtype=float)
    dm, p_value, difference = lear.diebold_mariano(actual - candidate, actual - baseline, h=1)
    metrics = pd.DataFrame([
        daily.evaluate(actual, baseline, "baseline"),
        daily.evaluate(actual, candidate, "opmr"),
    ])
    retained = bool(np.mean(np.abs(actual - candidate)) < np.mean(np.abs(actual - baseline)) and p_value < 0.05)
    comparison = pd.DataFrame([{
        "comparison": "opmr_vs_baseline",
        "n_days": len(actual),
        "baseline_mae_gbp": np.mean(np.abs(actual - baseline)),
        "opmr_mae_gbp": np.mean(np.abs(actual - candidate)),
        "baseline_rmse_gbp": np.sqrt(np.mean((actual - baseline) ** 2)),
        "opmr_rmse_gbp": np.sqrt(np.mean((actual - candidate) ** 2)),
        "dm_statistic": dm,
        "p_value": p_value,
        "mean_absolute_loss_difference_gbp": difference,
        "decision": "retain for independent confirmation" if retained else "close after this pre-specified test",
    }])
    return metrics, comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opmr-file", default="opmr_h48_context_development_2024.parquet")
    parser.add_argument("--label", default="development")
    args = parser.parse_args()
    development, holdout_start = prepare_development(
        pd.read_parquet(PROC / "neso_daily_features.parquet"),
        pd.read_parquet(PROC / args.opmr_file),
    )
    predictions = run(development)
    metrics, comparison = score(predictions)
    prefix = "159_opmr_development" if args.label == "development" else f"161_opmr_{args.label}"
    predictions.to_parquet(PROC / f"{prefix}_predictions.parquet", index=False)
    metrics.to_csv(RESULTS / f"{prefix}_metrics.csv", index=False)
    comparison.to_csv(RESULTS / f"{prefix}_comparison.csv", index=False)
    print(f"fixed holdout starts: {holdout_start.date().isoformat()}")
    print(f"development rows: {len(development)}, scored days: {len(predictions) // 2}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    main()
