"""Audit PN endpoint timestamp fields before intraday feature engineering."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
URL = "https://data.elexon.co.uk/bmrs/api/v1/balancing/physical/all"
PUBLICATION_FIELDS = {"publishTime", "publishDateTime", "publicationTime", "revisionTime", "revisionDateTime", "createdDateTime"}


def classify_schema(columns: set[str]) -> dict:
    publication_fields = sorted(PUBLICATION_FIELDS.intersection(columns))
    has_delivery_interval = {"timeFrom", "timeTo"}.issubset(columns)
    has_publication_timestamp = bool(publication_fields)
    return {
        "has_delivery_interval": has_delivery_interval,
        "has_publication_timestamp": has_publication_timestamp,
        "publication_fields": ";".join(publication_fields),
        "intraday_retrospective_status": "pass" if has_publication_timestamp else "reject",
        "reason": (
            "Publication or revision timestamp returned. Coverage and lead-time checks remain."
            if has_publication_timestamp else
            "Returned timestamps describe notified delivery intervals, not when the PN revision was published."
        ),
    }


def fetch_sample(settlement_date: str, settlement_period: int, dataset: str) -> list[dict]:
    response = requests.get(URL, params={
        "dataset": dataset,
        "settlementDate": settlement_date,
        "settlementPeriod": settlement_period,
        "format": "json",
    }, timeout=60)
    response.raise_for_status()
    return response.json()["data"]


def main(settlement_date: str, settlement_period: int, dataset: str) -> None:
    records = fetch_sample(settlement_date, settlement_period, dataset)
    fields = set().union(*(record.keys() for record in records)) if records else set()
    result = {
        "endpoint": URL,
        "dataset": dataset,
        "sample_settlement_date": settlement_date,
        "sample_settlement_period": settlement_period,
        "records": len(records),
        "fields": ";".join(sorted(fields)),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        **classify_schema(fields),
    }
    pd.DataFrame([result]).to_csv(RESULTS / "170_physical_notification_source_audit.csv", index=False)
    print(pd.DataFrame([result]).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--settlement-date", required=True)
    parser.add_argument("--settlement-period", type=int, default=24)
    parser.add_argument("--dataset", choices=["PN", "QPN", "MILS", "MELS"], default="PN")
    args = parser.parse_args()
    main(args.settlement_date, args.settlement_period, args.dataset)
