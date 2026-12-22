"""Apply the timestamp and historic-retention gate to intraday candidates."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
PUBLICATION_FIELDS = {"publishTime", "publishDateTime", "revisionTime", "revisionDateTime", "createdDateTime", "submissionTime"}


def classify_candidate(name: str, records: list[dict]) -> dict:
    fields = set().union(*(record.keys() for record in records)) if records else set()
    timestamp_fields = sorted(PUBLICATION_FIELDS.intersection(fields))
    if name == "bid_offer_data":
        return {
            "gate_status": "reject",
            "reason": "Historic BOD records expose delivery intervals and prices, but no submission, publication or revision timestamp.",
        }
    if name == "indicated_forecast_evolution":
        return {
            "gate_status": "reject",
            "reason": "No retained historic evolution records were returned for the audit sample, so the prior forecast vintage cannot be reconstructed.",
        }
    if name == "system_warnings":
        return {
            "gate_status": "reject",
            "reason": "Historic warnings expose publishTime but only warning type and free text, not a structured delivery interval. Reject from the first model rather than infer event timing from text.",
        }
    raise ValueError(f"Unknown candidate: {name}")


def fetch(path: str, params: dict) -> list[dict]:
    response = requests.get(f"{BASE}{path}", params={**params, "format": "json"}, timeout=60)
    response.raise_for_status()
    return response.json().get("data", [])


def audit() -> pd.DataFrame:
    samples = {
        "bid_offer_data": ("/balancing/bid-offer/all", {"settlementDate": "2024-10-14", "settlementPeriod": 35}),
        "indicated_forecast_evolution": ("/forecast/indicated/day-ahead/evolution", {"settlementDate": "2024-10-14", "settlementPeriod": 35, "boundary": "G"}),
        "system_warnings": ("/system/warnings", {"publishDateTimeFrom": "2024-01-01T00:00:00Z", "publishDateTimeTo": "2024-12-31T23:59:59Z"}),
    }
    rows = []
    for name, (path, params) in samples.items():
        records = fetch(path, params)
        fields = set().union(*(record.keys() for record in records)) if records else set()
        payload_hash = hashlib.sha256(json.dumps(records, sort_keys=True).encode("utf-8")).hexdigest()
        rows.append({
            "candidate": name, "endpoint": f"{BASE}{path}", "parameters": json.dumps(params, sort_keys=True),
            "records": len(records), "fields": ";".join(sorted(fields)),
            "timestamp_fields": ";".join(sorted(PUBLICATION_FIELDS.intersection(fields))),
            "warning_type_counts": json.dumps(Counter(row.get("warningType") for row in records), sort_keys=True) if name == "system_warnings" else "",
            "response_sha256": payload_hash, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            **classify_candidate(name, records),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    report = audit()
    report.to_csv(RESULTS / "179_intraday_candidate_source_audit.csv", index=False)
    print(report[["candidate", "records", "timestamp_fields", "gate_status", "reason"]].to_string(index=False))
