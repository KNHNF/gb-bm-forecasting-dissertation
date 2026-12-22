"""Collect daily Elexon context available by the h=48 forecast cut-off.

For delivery day D, this collector asks each historic endpoint for records
published no later than 00:00 UTC on D-1, then keeps only the D record. It is
deliberately separate from modelling so coverage and timing can be audited first.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import time

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
OUTPUT = ROOT / "data" / "processed" / "daily_h48_context.parquet"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
SOURCES = {
    "demand": "/forecast/demand/daily/history",
    "margin": "/forecast/margin/daily/history",
    "surplus": "/forecast/surplus/daily/history",
    "availability": "/forecast/availability/daily/history",
}


def fetch_rows(session: requests.Session, path: str, cutoff: datetime) -> list[dict]:
    for attempt in range(3):
        try:
            response = session.get(
                f"{BASE}{path}",
                params={"publishTime": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "format": "json"},
                timeout=20,
            )
            response.raise_for_status()
            return response.json().get("data", [])
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError("unreachable")


def record_for_day(rows: list[dict], delivery_day: date) -> list[dict]:
    target = delivery_day.isoformat()
    return [row for row in rows if row.get("forecastDate") == target]


def daily_record(session: requests.Session, delivery_day: date) -> dict[str, object]:
    cutoff = datetime.combine(delivery_day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
    record: dict[str, object] = {
        "delivery_date": delivery_day,
        "forecast_cutoff_utc": cutoff.isoformat(),
    }
    for name, path in SOURCES.items():
        rows = record_for_day(fetch_rows(session, path, cutoff), delivery_day)
        late_rows = [
            row for row in rows
            if row.get("publishTime") and pd.Timestamp(row["publishTime"]) > pd.Timestamp(cutoff)
        ]
        if late_rows:
            raise ValueError(f"{name} returned records after the h=48 cut-off for {delivery_day}")
        record[f"{name}_rows"] = len(rows)
        record[f"{name}_publish_time"] = max((row.get("publishTime") for row in rows), default=None)
        if name == "demand" and rows:
            record["national_demand_mw"] = rows[-1].get("nationalDemand")
            record["transmission_demand_mw"] = rows[-1].get("transmissionSystemDemand")
        elif name == "margin" and rows:
            record["margin_mw"] = rows[-1].get("margin")
        elif name == "surplus" and rows:
            record["surplus_mw"] = rows[-1].get("surplus")
        elif name == "availability" and rows:
            availability = pd.DataFrame(rows)
            record["availability_total_mw"] = availability["outputUsable"].sum()
            by_fuel = availability.groupby("fuelType", dropna=False)["outputUsable"].sum()
            for fuel, value in by_fuel.items():
                record[f"availability_{str(fuel).lower()}_mw"] = value
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--pause-seconds", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint-every", type=int, default=14)
    args = parser.parse_args()
    if args.end < args.start:
        raise ValueError("end must not be earlier than start")

    session = requests.Session()
    rows = []
    current = args.start
    while current <= args.end:
        rows.append(daily_record(session, current))
        print(current.isoformat(), flush=True)
        if len(rows) % args.checkpoint_every == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(args.output, index=False)
        current += timedelta(days=1)
        time.sleep(args.pause_seconds)
    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output, index=False)
    coverage = output[[column for column in output if column.endswith("_rows")]].gt(0).mean()
    print("coverage")
    print(coverage.to_string())


if __name__ == "__main__":
    main()
