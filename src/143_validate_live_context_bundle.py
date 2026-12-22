"""Validate and aggregate one captured live context bundle before model use."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "prospective_snapshots"
RESULTS = ROOT / "results"


def build_bundle(wind: pd.DataFrame, demand: pd.DataFrame, availability: pd.DataFrame) -> dict:
    if len(wind) not in [46, 48, 50]:
        raise ValueError("Wind snapshot must contain one complete settlement day.")
    if wind["Settlement_Period"].duplicated().any():
        raise ValueError("Wind snapshot has duplicate settlement periods.")
    if len(demand) != 1 or availability.empty:
        raise ValueError("Demand must have one daily record and availability must not be empty.")
    dates = {pd.Timestamp(wind["delivery_date"].iloc[0]).date(), pd.Timestamp(demand["delivery_date"].iloc[0]).date(), pd.Timestamp(availability["delivery_date"].iloc[0]).date()}
    if len(dates) != 1:
        raise ValueError("Snapshot sources refer to different delivery dates.")
    return {
        "delivery_date": str(dates.pop()),
        "wind_forecast_mean_mw": float(wind["Wind_Forecast"].mean()),
        "wind_forecast_peak_mw": float(wind["Wind_Forecast"].max()),
        "wind_capacity_mean_mw": float(wind["Capacity"].mean()),
        "settlement_periods": int(len(wind)),
        "national_demand_forecast_mw": float(demand["nationalDemand"].iloc[0]),
        "availability_total_mw": float(pd.to_numeric(availability["outputUsable"], errors="raise").sum()),
        "feature_status": "candidate_context_only_not_yet_model_selected",
    }


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    recorded_hash = manifest.pop("manifest_sha256", None)
    expected_hash = hashlib.sha256(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    if recorded_hash != expected_hash:
        raise ValueError("Live-context manifest hash does not match its recorded contents.")
    manifest["manifest_sha256"] = recorded_hash
    return manifest


def main(delivery_date: str, manifest_path: str) -> None:
    manifest = load_manifest(Path(manifest_path))
    if manifest["delivery_date"] != delivery_date:
        raise ValueError("Manifest delivery date does not match the requested bundle date.")
    records = {entry["source"]: entry for entry in manifest["sources"]}
    required = ["neso_operational_wind", "elexon_daily_demand", "elexon_fou2t14d_availability"]
    if any(name not in records or not records[name]["eligible"] for name in required):
        raise ValueError("Manifest does not contain eligible wind, demand and availability snapshots.")
    files = {name: RAW / records[name]["snapshot_file"] for name in required}
    if any(not path.exists() for path in files.values()):
        raise FileNotFoundError("One or more manifest snapshot files are missing.")
    bundle = build_bundle(*(pd.read_json(path) for path in files.values()))
    bundle["source_manifest_sha256"] = manifest["manifest_sha256"]
    bundle["weather_metadata_status"] = manifest["weather_run_metadata"]["status"]
    output = RESULTS / f"143_live_context_bundle_{delivery_date}.json"
    output.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(json.dumps(bundle, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery-date", required=True)
    parser.add_argument("--manifest", required=True, help="Manifest emitted by src/142_capture_live_context.py")
    args = parser.parse_args()
    main(args.delivery_date, args.manifest)
