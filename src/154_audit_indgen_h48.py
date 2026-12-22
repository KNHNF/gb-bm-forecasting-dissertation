"""Audit Elexon indicated generation separately for h=48 availability."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENDPOINT = "https://data.elexon.co.uk/bmrs/api/v1/forecast/indicated/day-ahead/history"
DELIVERY_DATES = [date(2025, 1, day) for day in (3, 4, 5)]


def audit_delivery_day(delivery_day: date) -> dict[str, object]:
    cutoff = datetime.combine(delivery_day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
    response = requests.get(
        ENDPOINT,
        params={"publishTime": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "format": "json"},
        timeout=60,
    )
    response.raise_for_status()
    rows = response.json().get("data", [])
    matching = [row for row in rows if row.get("settlementDate") == delivery_day.isoformat()]
    publish_times = [row.get("publishTime") for row in matching]
    return {
        "delivery_date": delivery_day.isoformat(),
        "h48_cutoff_utc": cutoff.isoformat(),
        "returned_rows": len(rows),
        "target_day_rows": len(matching),
        "target_day_publish_time": max(publish_times) if publish_times else None,
        "has_indicated_generation": bool(matching and "indicatedGeneration" in matching[0]),
        "status": "pass h=48" if matching else "reject for h=48, no target-day record by cut-off",
    }


def main() -> None:
    audit = pd.DataFrame([audit_delivery_day(day) for day in DELIVERY_DATES])
    audit.to_csv(RESULTS / "154_indgen_h48_source_audit.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
