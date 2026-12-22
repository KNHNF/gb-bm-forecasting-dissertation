"""Create one immutable daily h=48 forecast from a validated live context bundle."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HISTORY = PROC / "neso_daily_features.parquet"
CALIBRATION_ROWS = 730
FEATURE_COLUMNS = [
    "cost_lag1_gbp", "cost_lag7_gbp", "wind_forecast_mean_mw",
    "wind_forecast_peak_mw", "wind_capacity_mean_mw", "availability_total_mw",
    "day_of_week", "month_sin", "month_cos",
]
XGB_PARAMS = {
    "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "random_state": 42, "n_jobs": -1,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(path: Path) -> dict:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    required = {"delivery_date", "source_manifest_sha256", *FEATURE_COLUMNS[2:]}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Live context bundle is missing fields: {sorted(missing)}")
    if len(str(bundle["source_manifest_sha256"])) != 64:
        raise ValueError("Live context bundle has an invalid source manifest hash.")
    return bundle


def build_forecast_row(history: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    delivery_date = pd.Timestamp(bundle["delivery_date"]).normalize()
    required = {"date", "neso_daily_cost_gbp", "is_feature_complete", *FEATURE_COLUMNS}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"Historical feature table is missing columns: {sorted(missing)}")
    work = history.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    if work["date"].duplicated().any():
        raise ValueError("Historical feature table has duplicate dates.")
    if (work["date"] >= delivery_date).any():
        raise ValueError("Historical feature table contains target information on or after delivery.")
    yesterday = delivery_date - pd.Timedelta(days=1)
    week_ago = delivery_date - pd.Timedelta(days=7)
    target_by_date = work.set_index("date")["neso_daily_cost_gbp"]
    if yesterday not in target_by_date.index:
        raise ValueError("Historical target is stale: the previous delivery day is unavailable.")
    if week_ago not in target_by_date.index:
        raise ValueError("Historical target is stale: the seven-day lag is unavailable.")
    train = work.loc[work["is_feature_complete"]].sort_values("date").tail(CALIBRATION_ROWS).copy()
    if len(train) != CALIBRATION_ROWS:
        raise ValueError("Historical feature table has fewer than 730 complete calibration rows.")
    if train["date"].max() != yesterday:
        raise ValueError("Historical feature table is stale: complete features do not reach the previous delivery day.")
    row = pd.DataFrame([{
        "date": delivery_date,
        "cost_lag1_gbp": float(target_by_date.loc[yesterday]),
        "cost_lag7_gbp": float(target_by_date.loc[week_ago]),
        "wind_forecast_mean_mw": float(bundle["wind_forecast_mean_mw"]),
        "wind_forecast_peak_mw": float(bundle["wind_forecast_peak_mw"]),
        "wind_capacity_mean_mw": float(bundle["wind_capacity_mean_mw"]),
        "availability_total_mw": float(bundle["availability_total_mw"]),
        "day_of_week": int(delivery_date.dayofweek),
        "month_sin": float(np.sin(2 * np.pi * delivery_date.month / 12)),
        "month_cos": float(np.cos(2 * np.pi * delivery_date.month / 12)),
    }])
    return row, train


def forecast(row: pd.DataFrame, train: pd.DataFrame) -> float:
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(train[FEATURE_COLUMNS], train["neso_daily_cost_gbp"])
    return float(model.predict(row[FEATURE_COLUMNS])[0])


def main(bundle_path: Path, history_path: Path, output: Path | None) -> None:
    bundle = load_bundle(bundle_path)
    row, train = build_forecast_row(pd.read_parquet(history_path), bundle)
    delivery_date = row["date"].iloc[0].date().isoformat()
    output = output or RESULTS / f"167_asof_daily_forecast_{delivery_date}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing frozen forecast: {output}")
    result = {
        "delivery_date": delivery_date,
        "forecast_cutoff_utc": f"{delivery_date}T00:00:00+00:00",
        "forecast_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": "daily_h48_xgb_fixed_v1",
        "point_forecast_gbp": forecast(row, train),
        "source_manifest_sha256": bundle["source_manifest_sha256"],
        "history_sha256": sha256_file(history_path),
        "calibration_rows": CALIBRATION_ROWS,
        "feature_values": {column: float(row[column].iloc[0]) for column in FEATURE_COLUMNS},
        "scope": "prospective_daily_h48_forecast_not_operator_instruction",
    }
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.bundle, args.history, args.output)
