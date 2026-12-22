"""Create reproducibility and completeness records for the APX day-ahead extract."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "market_index" / "apx_day_ahead_chunks"
PROCESSED_FILE = ROOT / "data" / "processed" / "apx_day_ahead_price.parquet"
RESULTS_DIR = ROOT / "results"
MANIFEST_FILE = RESULTS_DIR / "70_apx_raw_manifest.csv"
INCOMPLETE_FILE = RESULTS_DIR / "70_apx_incomplete_delivery_days.csv"
SUMMARY_FILE = RESULTS_DIR / "70_apx_provenance_summary.md"
LONDON = ZoneInfo("Europe/London")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_periods(delivery_date: pd.Timestamp) -> int:
    local_start = datetime.combine(delivery_date.date(), time.min, tzinfo=LONDON)
    local_end = local_start + timedelta(days=1)
    return round((local_end.astimezone(timezone.utc) - local_start.astimezone(timezone.utc)).total_seconds() / 1800)


def audit_manifest(paths: list[Path]) -> tuple[list[dict[str, object]], set[str]]:
    rows: list[dict[str, object]] = []
    observed_fields: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            records = json.load(handle)
        observed_fields.update(key for record in records for key in record)
        apx = [record for record in records if record.get("dataProvider") == "APXMIDP"]
        timestamps = [record.get("startTime") for record in apx if record.get("startTime")]
        rows.append(
            {
                "filename": path.name,
                "requested_delivery_date": path.stem.removeprefix("delivery_"),
                "local_file_modified_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "raw_records": len(records),
                "apxmidp_records": len(apx),
                "apx_start_utc_min": min(timestamps, default=""),
                "apx_start_utc_max": max(timestamps, default=""),
            }
        )
    return rows, observed_fields


def audit_completeness() -> pd.DataFrame:
    columns = ["settlementDate", "settlementPeriod", "apx_day_ahead_price"]
    frame = pd.read_parquet(PROCESSED_FILE, columns=columns)
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    daily = frame.groupby("settlementDate", as_index=False).agg(
        apx_period_count=("settlementPeriod", "nunique"),
        apx_price_missing=("apx_day_ahead_price", lambda value: int(value.isna().sum())),
    )
    daily["expected_settlement_periods"] = daily["settlementDate"].map(expected_periods)
    daily["status"] = "complete"
    daily.loc[daily["apx_period_count"] != daily["expected_settlement_periods"], "status"] = "incomplete_or_nonstandard"
    daily.loc[daily["apx_price_missing"] > 0, "status"] = "missing_price"
    return daily.loc[daily["status"] != "complete"].sort_values("settlementDate")


def write_summary(manifest: list[dict[str, object]], incomplete: pd.DataFrame, fields: set[str]) -> None:
    first = min(row["requested_delivery_date"] for row in manifest)
    last = max(row["requested_delivery_date"] for row in manifest)
    field_text = ", ".join(sorted(fields))
    text = f"""# APX raw provenance and completeness audit

Generated: {datetime.now(timezone.utc).isoformat()}

## Scope

- Raw chunk files: {len(manifest):,}
- Requested delivery-date range: {first} to {last}
- Raw fields observed: {field_text}
- `local_file_modified_utc` is a local filesystem timestamp. It is useful for reproducibility only and is not evidence of the historical APX publication time.
- No source publication timestamp, version identifier or revision history is present in these raw records.

## Outputs

- `results/70_apx_raw_manifest.csv`: one SHA-256 hash and local-file timestamp per immutable raw chunk.
- `results/70_apx_incomplete_delivery_days.csv`: processed APX delivery dates whose unique settlement-period count differs from the expected 46, 48 or 50 periods for that London calendar day, or which contain a missing price.

## Result

- Delivery dates requiring review: {len(incomplete):,}
- These records establish exactly which local raw files were used. They do not remove the unresolved historic-vintage limitation. The APX feature remains sensitivity-only until Elexon confirms whether the historic MID archive retains the original day-ahead publication snapshot and whether revisions are possible.
"""
    SUMMARY_FILE.write_text(text, encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    paths = sorted(RAW_DIR.glob("delivery_*.json"))
    if not paths:
        raise FileNotFoundError(f"No APX chunks found in {RAW_DIR}")
    manifest, fields = audit_manifest(paths)
    with MANIFEST_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    incomplete = audit_completeness()
    incomplete.to_csv(INCOMPLETE_FILE, index=False, date_format="%Y-%m-%d")
    write_summary(manifest, incomplete, fields)
    print(f"Wrote {MANIFEST_FILE}")
    print(f"Wrote {INCOMPLETE_FILE}")
    print(f"Wrote {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
