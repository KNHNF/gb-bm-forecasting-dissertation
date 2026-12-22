"""Capture timestamped NESO wind and Elexon daily demand and margin context."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "prospective_snapshots"
RESULTS = ROOT / "results"
SOURCES = {
    "neso_operational_wind": "https://api.neso.energy/api/3/action/datastore_search?resource_id=b1ae17c2-cc5e-4254-9bbf-3eddcf30d033&limit=100000",
    "elexon_daily_demand": "https://data.elexon.co.uk/bmrs/api/v1/forecast/demand/daily?format=json",
    "elexon_daily_margin": "https://data.elexon.co.uk/bmrs/api/v1/forecast/margin/daily?format=json",
    "elexon_fou2t14d_availability": "https://data.elexon.co.uk/bmrs/api/v1/datasets/FOU2T14D",
    "neso_daily_opmr": "https://api.neso.energy/dataset/8e0c417f-ee54-4c8b-8ed2-0d64b042c6ed/resource/0eede912-8820-4c66-a58a-f7436d36b95f/download/csv_opmr_daily.csv",
}


def select_for_date(name: str, payload: dict, date: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    if name == "neso_operational_wind":
        frame = pd.DataFrame(payload["result"]["records"])
        frame["delivery_date"] = pd.to_datetime(frame["Date"]).dt.normalize()
        frame["issue_time"] = pd.to_datetime(frame["ForecastDatetime"], utc=True)
        result = frame.loc[frame.delivery_date.eq(date) & frame.issue_time.lt(cutoff)].copy()
        return result.sort_values("issue_time").drop_duplicates("Settlement_Period", keep="last")
    frame = pd.DataFrame(payload["data"])
    frame["delivery_date"] = pd.to_datetime(frame["forecastDate"]).dt.normalize()
    frame["issue_time"] = pd.to_datetime(frame["publishTime"], utc=True)
    return frame.loc[frame.delivery_date.eq(date) & frame.issue_time.lt(cutoff)].copy()


def select_opmr_for_date(content: bytes, date: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Select the latest OPMR issue published before delivery begins."""
    frame = pd.read_csv(BytesIO(content))
    frame["delivery_date"] = pd.to_datetime(frame["Date"]).dt.normalize()
    frame["issue_time"] = pd.to_datetime(frame["Publish Date"], utc=True)
    selected = frame.loc[frame["delivery_date"].eq(date) & frame["issue_time"].lt(cutoff)].copy()
    return selected.sort_values("issue_time").drop_duplicates("delivery_date", keep="last")


def select_fou2t14d_for_date(payload: dict, date: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    frame = pd.DataFrame(payload["data"])
    frame["delivery_date"] = pd.to_datetime(frame["forecastDate"]).dt.normalize()
    frame["issue_time"] = pd.to_datetime(frame["publishTime"], utc=True)
    selected = frame.loc[frame["delivery_date"].eq(date) & frame["issue_time"].lt(cutoff)].copy()
    if selected.empty:
        return selected
    keys = ["fuelType", "interconnectorName", "systemZone"]
    return selected.sort_values("issue_time").drop_duplicates(keys, keep="last")


def load_weather_metadata(path: str | None) -> dict:
    if path is None:
        return {"status": "not_captured", "reason": "No forecast-weather source is configured for the live trial."}
    metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"source", "model_run_utc", "captured_at_utc"}
    missing = required.difference(metadata)
    if missing:
        raise ValueError(f"weather metadata missing fields: {sorted(missing)}")
    metadata["status"] = "captured"
    return metadata


def h48_cutoff(delivery_date: pd.Timestamp) -> pd.Timestamp:
    """Return midnight UTC at the start of delivery day D."""
    return delivery_date.normalize().tz_localize("UTC")


def validate_capture_time(captured: datetime, cutoff: pd.Timestamp) -> None:
    if captured < cutoff.to_pydatetime():
        raise ValueError("Live context must be captured at or after the delivery-day cut-off.")


def main(delivery_date: str, weather_metadata_path: str | None = None) -> None:
    date = pd.Timestamp(delivery_date).normalize()
    cutoff = h48_cutoff(date)
    captured = datetime.now(UTC)
    validate_capture_time(captured, cutoff)
    RAW.mkdir(parents=True, exist_ok=True)
    audit = []
    for name, url in SOURCES.items():
        if name == "elexon_fou2t14d_availability":
            response = requests.get(url, params={
                "publishDateTimeFrom": (date - pd.Timedelta(days=7)).strftime("%Y-%m-%dT00:00:00Z"),
                "publishDateTimeTo": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "format": "json",
            }, timeout=60)
        else:
            response = requests.get(url, timeout=60)
        response.raise_for_status()
        if name == "neso_daily_opmr":
            selected = select_opmr_for_date(response.content, date, cutoff)
        elif name == "elexon_fou2t14d_availability":
            selected = select_fou2t14d_for_date(response.json(), date, cutoff)
        else:
            selected = select_for_date(name, response.json(), date, cutoff)
        body = selected.to_json(orient="records", date_format="iso").encode()
        digest = hashlib.sha256(body).hexdigest()
        path = RAW / f"{name}_{date.date()}_{captured.strftime('%Y%m%dT%H%M%SZ')}.json"
        path.write_bytes(body)
        audit.append({"source": name, "delivery_date": str(date.date()), "cutoff_utc": cutoff.isoformat(), "captured_at_utc": captured.isoformat(), "records": len(selected), "eligible": not selected.empty, "sha256": digest, "url": url, "snapshot_file": path.name})
    weather_metadata = load_weather_metadata(weather_metadata_path)
    manifest = {
        "delivery_date": str(date.date()),
        "forecast_cutoff_utc": cutoff.isoformat(),
        "captured_at_utc": captured.isoformat(),
        "sources": audit,
        "weather_run_metadata": weather_metadata,
    }
    manifest_body = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_body).hexdigest()
    manifest_path = RAW / f"live_context_{date.date()}_{captured.strftime('%Y%m%dT%H%M%SZ')}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    audit_frame = pd.DataFrame(audit)
    audit_frame.to_csv(RESULTS / "142_live_context_source_audit.csv", index=False)
    print(f"manifest: {manifest_path}")
    print(f"manifest_sha256: {manifest['manifest_sha256']}")
    print(audit_frame[["source", "records", "eligible", "sha256"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery-date", required=True)
    parser.add_argument("--weather-run-metadata", help="Path to a JSON file with source, model_run_utc and captured_at_utc")
    args = parser.parse_args()
    main(args.delivery_date, args.weather_run_metadata)
