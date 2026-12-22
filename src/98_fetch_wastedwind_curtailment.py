"""Fetch monthly GB wind curtailment volume/cost from wastedwind.energy's
own live API (found via network-request inspection, not documented
anywhere; the UKERC piece's own transmission-unavailability data source,
NESO's Operational Transparency Forum, is not downloadable at all, this
is a real usable alternative surfaced while investigating that lead).

Endpoint: https://wastedwind.energy/api/summary/{year}, returns monthly
bidVolumeMWh/bidCost/turnUpVolume/turnUpCost. No documented licence page
found; this is a third-party site processing public Elexon settlement
data (per the UKERC piece's own description of it), treat as a
third-party derived series, not an official NESO/Elexon publication,
and re-verify against Elexon's own constraint data before treating as
report-grade evidence.

Monthly resolution only (no daily endpoint found via reasonable guessing
of URL patterns). A lagged MONTHLY feature (last month's total, known
with certainty once that month closes) is the only admissible h=48
construction, same-month or any finer same-period value would not be
known in advance.

Outputs:
  data/raw/wastedwind_curtailment/monthly_2019-2026.csv (raw, immutable)
  results/98_wastedwind_raw_manifest.csv (provenance)
"""

import csv
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "wastedwind_curtailment"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

YEARS = range(2019, 2027)
API = "https://wastedwind.energy/api/summary"


def fetch_year(year: int) -> list[dict]:
    with urllib.request.urlopen(f"{API}/{year}", timeout=30) as fh:
        d = json.load(fh)
    return d.get("data", [])


def main():
    out_path = RAW_DIR / "monthly_2019-2026.csv"
    if out_path.exists():
        print(f"{out_path.name} already exists, not overwritten.")
        df = pd.read_csv(out_path)
    else:
        rows = []
        for year in YEARS:
            recs = fetch_year(year)
            print(f"  {year}: {len(recs)} months")
            rows.extend(recs)
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")

    manifest_path = RESULTS / "98_wastedwind_raw_manifest.csv"
    digest = hashlib.sha256()
    with open(out_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "rows", "source_url", "retrieved_at_utc", "resolution", "note"])
        w.writerow([out_path.name, digest.hexdigest(), len(df), API,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"), "monthly",
                    "Third-party site (wastedwind.energy) processing public Elexon settlement "
                    "data, not an official NESO/Elexon publication. No documented licence page "
                    "found. Re-verify against Elexon's own data before citing as report evidence."])
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
