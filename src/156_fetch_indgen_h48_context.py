"""Collect historical Elexon INDGEN records available before delivery day D.

The output remains a source-validation table until coverage, revisions and an
incremental-value test have passed. It is not merged into the headline model.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import time

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
OUTPUT = ROOT / "data" / "processed" / "indgen_h48_context.parquet"
ENDPOINT = "https://data.elexon.co.uk/bmrs/api/v1/forecast/indicated/day-ahead/history"


def cutoff_for(delivery_day: date) -> datetime:
    """Return the day-ahead cut-off for the headline h=48 task."""
    return datetime.combine(delivery_day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)


def select_target_rows(rows: list[dict], delivery_day: date, cutoff: datetime) -> list[dict]:
    """Keep only target-day values published by the headline cut-off."""
    selected = [row.copy() for row in rows if row.get("settlementDate") == delivery_day.isoformat()]
    late = [row for row in selected if pd.Timestamp(row["publishTime"]) > pd.Timestamp(cutoff)]
    if late:
        raise ValueError(f"INDGEN returned a target-day record after the h=48 cut-off for {delivery_day}")
    for row in selected:
        row["delivery_date"] = delivery_day.isoformat()
        row["forecast_cutoff_utc"] = cutoff.isoformat()
    return selected


def fetch_day(session: requests.Session, delivery_day: date) -> list[dict]:
    cutoff = cutoff_for(delivery_day)
    response = session.get(
        ENDPOINT,
        params={"publishTime": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "format": "json"},
        timeout=30,
    )
    response.raise_for_status()
    return select_target_rows(response.json().get("data", []), delivery_day, cutoff)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint-every", type=int, default=14)
    parser.add_argument("--pause-seconds", type=float, default=0.05)
    args = parser.parse_args()
    if args.end < args.start:
        raise ValueError("end must not be earlier than start")

    session = requests.Session()
    rows: list[dict] = []
    current = args.start
    while current <= args.end:
        rows.extend(fetch_day(session, current))
        print(current.isoformat(), flush=True)
        if (current - args.start).days % args.checkpoint_every == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(args.output, index=False)
        current += timedelta(days=1)
        time.sleep(args.pause_seconds)
    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output, index=False)
    print(f"rows: {len(output):,}; dates: {output['delivery_date'].nunique():,}")


if __name__ == "__main__":
    main()
