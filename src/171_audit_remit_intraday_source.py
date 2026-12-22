"""Audit REMIT timestamps and historic retention for a 2-hour warning study."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/REMIT"
REQUIRED_FIELDS = {"publishTime", "revisionNumber", "eventStartTime", "eventEndTime", "unavailableCapacity"}


def classify_schema(columns: set[str]) -> dict:
    missing = sorted(REQUIRED_FIELDS.difference(columns))
    passed = not missing
    return {
        "schema_status": "provisional_pass" if passed else "reject",
        "missing_required_fields": ";".join(missing),
        "revision_reconstruction_required": passed,
        "reason": (
            "REMIT has a publication timestamp, event interval, revision field and unavailable MW. "
            "Select only messages published by each cut-off and reconstruct active notices before modelling."
            if passed else "Required publication, revision, event or MW field is absent."
        ),
    }


def fetch_window(start: str, end: str) -> list[dict]:
    response = requests.get(URL, params={
        "publishDateTimeFrom": start,
        "publishDateTimeTo": end,
        "format": "json",
    }, timeout=60)
    response.raise_for_status()
    return response.json()["data"]


def audit_window(label: str, start: str, end: str) -> dict:
    records = fetch_window(start, end)
    fields = set().union(*(record.keys() for record in records)) if records else set()
    return {
        "window": label,
        "publish_from_utc": start,
        "publish_to_utc": end,
        "records": len(records),
        "fields": ";".join(sorted(fields)),
        **classify_schema(fields),
    }


def main() -> None:
    rows = [
        audit_window("historic_2024", "2024-10-13T00:00:00Z", "2024-10-14T00:00:00Z"),
        audit_window("recent_2026", "2026-10-13T00:00:00Z", "2026-10-14T00:00:00Z"),
    ]
    for row in rows:
        row["endpoint"] = URL
        row["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS / "171_remit_intraday_source_audit.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    main()
