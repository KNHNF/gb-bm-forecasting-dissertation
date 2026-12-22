"""Probe timestamped historic Elexon sources for h=48 feature eligibility.

This is an audit, not feature engineering. A passing source still needs a full
coverage pull, an as-of join and a development-only value test.
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
PUBLISH_TIME = "2025-01-01T00:00:00Z"
SOURCES = {
    "daily_demand": "/forecast/demand/daily/history",
    "daily_margin": "/forecast/margin/daily/history",
    "daily_surplus": "/forecast/surplus/daily/history",
    "daily_availability": "/forecast/availability/daily/history",
    "indicated_day_ahead": "/forecast/indicated/day-ahead/history",
}


def source_audit(name: str, path: str) -> dict[str, object]:
    response = requests.get(
        f"https://data.elexon.co.uk/bmrs/api/v1{path}",
        params={"publishTime": PUBLISH_TIME, "format": "json"},
        timeout=60,
    )
    response.raise_for_status()
    rows = response.json().get("data", [])
    fields = sorted({field for row in rows for field in row})
    publish_times = [row.get("publishTime") for row in rows if row.get("publishTime")]
    delivery_dates = [row.get("forecastDate") or row.get("settlementDate") for row in rows]
    return {
        "source": name,
        "path": path,
        "probe_publish_time_utc": PUBLISH_TIME,
        "rows": len(rows),
        "has_publish_time": bool(publish_times),
        "earliest_returned_publish_time": min(publish_times) if publish_times else None,
        "latest_returned_publish_time": max(publish_times) if publish_times else None,
        "delivery_dates": ", ".join(sorted({str(value) for value in delivery_dates if value})[:3]),
        "fields": ", ".join(fields),
        "audit_status": "pass schema and historic-vintage probe" if rows and publish_times else "fail probe",
        "next_gate": "full development-period pull and as-of h=48 join",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    rows = [source_audit(name, path) for name, path in SOURCES.items()]
    pd.DataFrame(rows).to_csv(RESULTS / "148_h48_historic_source_audit.csv", index=False)
    print(f"audited {len(rows)} timestamped historic sources")


if __name__ == "__main__":
    main()
