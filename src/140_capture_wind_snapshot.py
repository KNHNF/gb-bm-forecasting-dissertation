"""Capture an immutable NESO wind-input snapshot for a future h=48 trial."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "prospective_snapshots"
RESOURCE_ID = "b1ae17c2-cc5e-4254-9bbf-3eddcf30d033"
API = "https://api.neso.energy/api/3/action/datastore_search"


def select_snapshot(records: list[dict], delivery_date: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    required = {"Date", "Settlement_Period", "Wind_Forecast", "ForecastDatetime"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"NESO response missing columns: {sorted(missing)}")
    frame["delivery_date"] = pd.to_datetime(frame["Date"]).dt.normalize()
    frame["forecast_timestamp_utc"] = pd.to_datetime(frame["ForecastDatetime"], utc=True)
    selected = frame.loc[
        frame["delivery_date"].eq(delivery_date.normalize())
        & frame["forecast_timestamp_utc"].lt(cutoff)
    ].copy()
    if selected.empty:
        raise ValueError("No pre-cutoff wind records found for the requested delivery date.")
    return selected.sort_values("forecast_timestamp_utc").drop_duplicates("Settlement_Period", keep="last")


def h48_cutoff(delivery_date: pd.Timestamp) -> pd.Timestamp:
    """Return midnight UTC at the start of delivery day D."""
    return delivery_date.normalize().tz_localize("UTC")


def main(delivery_date: str) -> None:
    date = pd.Timestamp(delivery_date)
    cutoff = h48_cutoff(date)
    captured = datetime.now(UTC)
    query = urlencode({"resource_id": RESOURCE_ID, "limit": 100_000})
    url = f"{API}?{query}"
    with urlopen(url, timeout=120) as response:
        payload = json.load(response)
    rows = payload["result"]["records"]
    selected = select_snapshot(rows, date, cutoff)
    body = selected.to_json(orient="records", date_format="iso").encode("utf-8")
    digest = hashlib.sha256(body).hexdigest()
    RAW.mkdir(parents=True, exist_ok=True)
    stem = f"wind_{date.date()}_{captured.strftime('%Y%m%dT%H%M%SZ')}"
    (RAW / f"{stem}.json").write_bytes(body)
    manifest = {
        "delivery_date": date.date().isoformat(), "forecast_cutoff_utc": cutoff.isoformat(),
        "captured_at_utc": captured.isoformat(), "source_url": url, "resource_id": RESOURCE_ID,
        "records": len(selected), "source_manifest_sha256": digest,
    }
    (RAW / f"{stem}.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery-date", required=True, help="Future YYYY-MM-DD delivery date")
    args = parser.parse_args()
    main(args.delivery_date)
