"""Audit three NESO operational forecast families for historic h=48 use.

This is a source-timing audit. It does not create features or run a model.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
SOURCES = {
    "daily_opmr": {
        "url": "https://api.neso.energy/dataset/8e0c417f-ee54-4c8b-8ed2-0d64b042c6ed/resource/0eede912-8820-4c66-a58a-f7436d36b95f/download/csv_opmr_daily.csv",
        "publish_column": "Publish Date",
        "delivery_column": "Date",
        "purpose": "daily operating-margin forecast",
    },
    "national_daily_nrapm": {
        "url": "https://api.neso.energy/dataset/64151a33-3075-437d-bf11-fc00f297520e/resource/4c391daa-14e2-4991-a476-5539033ebb3d/download/dailynrapmresult.csv",
        "publish_column": None,
        "delivery_column": "Date",
        "purpose": "daily negative-reserve risk forecast",
    },
    "daily_bsuos_2022_23": {
        "url": "https://api.neso.energy/dataset/a8368560-87ac-4d31-85b7-625322430456/resource/b98095a8-310a-4fee-8d51-e20531c49465/download/daily-bsuos-forecast-2022-23.csv",
        "publish_column": None,
        "delivery_column": "Date",
        "purpose": "historic half-hourly BSUoS forecast",
    },
}


def audit_frame(name: str, frame: pd.DataFrame, source: dict[str, str | None], digest: str) -> dict[str, object]:
    """Return the eligibility record for one downloaded source frame."""
    publish_column = source["publish_column"]
    delivery_column = source["delivery_column"]
    base = {
        "source": name,
        "purpose": source["purpose"],
        "rows": len(frame),
        "columns": ", ".join(frame.columns),
        "delivery_column": delivery_column,
        "publish_column": publish_column,
        "sha256": digest,
    }
    if not publish_column or publish_column not in frame.columns:
        return base | {
            "dated_rows": int(frame[delivery_column].notna().sum()),
            "h48_eligible_rows": 0,
            "minimum_lead_days": None,
            "maximum_lead_days": None,
            "status": "reject, no per-record publication timestamp",
            "next_gate": "archive issue-time evidence before any feature use",
        }

    published = pd.to_datetime(frame[publish_column], errors="coerce", utc=True)
    delivered = pd.to_datetime(frame[delivery_column], errors="coerce", utc=True)
    lead_days = (delivered.dt.normalize() - published.dt.normalize()).dt.days
    valid = lead_days.notna()
    # The headline h=48 task forecasts all 48 settlement periods of day D
    # before D begins. Date-level sources must therefore be known by D-1.
    h48 = lead_days >= 1
    return base | {
        "dated_rows": int(valid.sum()),
        "h48_eligible_rows": int(h48.sum()),
        "minimum_lead_days": int(lead_days[valid].min()),
        "maximum_lead_days": int(lead_days[valid].max()),
        "status": "pass historic timing audit" if h48.any() else "reject, no h=48 rows",
        "next_gate": "coverage pull and development-only incremental-value test" if h48.any() else "retain as non-h=48 source only",
    }


def main() -> None:
    rows = []
    for name, source in SOURCES.items():
        response = requests.get(source["url"], timeout=60)
        response.raise_for_status()
        content = response.content
        # Historic BSUoS files contain a legacy pound-sign header.
        frame = pd.read_csv(BytesIO(content), encoding="latin1")
        rows.append(audit_frame(name, frame, source, sha256(content).hexdigest()))
    audit = pd.DataFrame(rows)
    audit.to_csv(RESULTS / "155_neso_operational_forecast_source_audit.csv", index=False)
    print(audit[["source", "rows", "dated_rows", "h48_eligible_rows", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
