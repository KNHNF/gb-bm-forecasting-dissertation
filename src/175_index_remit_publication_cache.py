"""Create compact, immutable Parquet indexes from cached REMIT JSON files."""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "remit_publications"
INDEX = ROOT / "data" / "processed" / "remit_publication_index"
KEEP = [
    "mrid", "revisionNumber", "publishTime", "eventStartTime", "eventEndTime",
    "eventStatus", "unavailableCapacity", "fuelType", "assetId", "normalCapacity",
]


def index_year(year: int) -> Path:
    paths = sorted(RAW.glob(f"remit_published_{year}-*.json"))
    if not paths:
        raise ValueError(f"No cached REMIT publication files found for {year}.")
    records = []
    for path in paths:
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    frame = pd.DataFrame(records).reindex(columns=KEEP)
    for column in ["publishTime", "eventStartTime", "eventEndTime"]:
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce", format="mixed")
    frame["revisionNumber"] = pd.to_numeric(frame["revisionNumber"], errors="coerce")
    path = INDEX / f"remit_publications_{year}.parquet"
    INDEX.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    print(f"{year}: {len(frame):,} messages -> {path.name}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    args = parser.parse_args()
    for year in range(args.start_year, args.end_year + 1):
        index_year(year)
