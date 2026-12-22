"""Create one immutable prospective daily forecast without realised-cost lags."""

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
RAW = ROOT / "data" / "raw" / "prospective_snapshots"
RESULTS = ROOT / "results"
HISTORY = PROC / "neso_daily_features.parquet"
CALIBRATION_ROWS = 730
CONTEXT_ONLY_COLUMNS = [
    "wind_forecast_mean_mw", "wind_forecast_peak_mw", "wind_capacity_mean_mw",
    "availability_total_mw", "day_of_week", "month_sin", "month_cos",
]
XGB_PARAMS = {
    "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "random_state": 42, "n_jobs": -1,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    recorded_hash = manifest.pop("manifest_sha256", None)
    expected_hash = hashlib.sha256(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    if recorded_hash != expected_hash:
        raise ValueError("Live-context manifest hash does not match its recorded contents.")
    manifest["manifest_sha256"] = recorded_hash
    return manifest


def load_bundle(path: Path, manifest: dict) -> dict:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    required = {"delivery_date", "source_manifest_sha256", *CONTEXT_ONLY_COLUMNS[:4]}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Live context bundle is missing fields: {sorted(missing)}")
    if bundle["delivery_date"] != manifest["delivery_date"]:
        raise ValueError("Live context bundle delivery date does not match the manifest.")
    if bundle["source_manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Live context bundle is not linked to the supplied manifest.")
    return bundle


def validate_manifest_for_forecast(manifest: dict) -> None:
    delivery = pd.Timestamp(manifest["delivery_date"]).normalize().tz_localize("UTC")
    cutoff = pd.Timestamp(manifest["forecast_cutoff_utc"], tz="UTC")
    captured = pd.Timestamp(manifest["captured_at_utc"], tz="UTC")
    required = {"neso_operational_wind", "elexon_daily_demand", "elexon_fou2t14d_availability"}
    available = {record["source"] for record in manifest["sources"] if record["eligible"]}
    if cutoff != delivery or captured < cutoff or not required.issubset(available):
        raise ValueError("Manifest does not pass the prospective context source gate.")


def build_forecast_row(history: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    delivery_date = pd.Timestamp(bundle["delivery_date"]).normalize()
    required = {"date", "neso_daily_cost_gbp", *CONTEXT_ONLY_COLUMNS}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"Historical feature table is missing columns: {sorted(missing)}")
    work = history.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    if (work["date"] >= delivery_date).any():
        raise ValueError("Historical feature table contains target information on or after delivery.")
    train = work.dropna(subset=["neso_daily_cost_gbp", *CONTEXT_ONLY_COLUMNS]).sort_values("date").tail(CALIBRATION_ROWS)
    if len(train) != CALIBRATION_ROWS:
        raise ValueError("Historical feature table has fewer than 730 complete calibration rows.")
    row = pd.DataFrame([{
        "date": delivery_date,
        "wind_forecast_mean_mw": float(bundle["wind_forecast_mean_mw"]),
        "wind_forecast_peak_mw": float(bundle["wind_forecast_peak_mw"]),
        "wind_capacity_mean_mw": float(bundle["wind_capacity_mean_mw"]),
        "availability_total_mw": float(bundle["availability_total_mw"]),
        "day_of_week": int(delivery_date.dayofweek),
        "month_sin": float(np.sin(2 * np.pi * delivery_date.month / 12)),
        "month_cos": float(np.cos(2 * np.pi * delivery_date.month / 12)),
    }])
    return row, train


def main(bundle_path: Path, manifest_path: Path, history_path: Path, output: Path | None) -> None:
    manifest = load_manifest(manifest_path)
    validate_manifest_for_forecast(manifest)
    bundle = load_bundle(bundle_path, manifest)
    row, train = build_forecast_row(pd.read_parquet(history_path), bundle)
    delivery_date = row["date"].iloc[0].date().isoformat()
    output = output or RESULTS / f"169_context_only_prospective_forecast_{delivery_date}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing prospective forecast: {output}")
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(train[CONTEXT_ONLY_COLUMNS], train["neso_daily_cost_gbp"])
    result = {
        "delivery_date": delivery_date,
        "forecast_cutoff_utc": manifest["forecast_cutoff_utc"],
        "forecast_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": "daily_h48_context_only_xgb_development_candidate_v1",
        "point_forecast_gbp": float(model.predict(row[CONTEXT_ONLY_COLUMNS])[0]),
        "source_manifest_sha256": manifest["manifest_sha256"],
        "history_sha256": sha256_file(history_path),
        "calibration_rows": CALIBRATION_ROWS,
        "feature_values": {column: float(row[column].iloc[0]) for column in CONTEXT_ONLY_COLUMNS},
        "scope": "prospective_context_only_candidate_not_headline_model_or_operator_instruction",
    }
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.bundle, args.manifest, args.history, args.output)
