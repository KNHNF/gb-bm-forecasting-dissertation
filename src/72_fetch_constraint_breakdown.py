"""Fetch NESO's Constraint Breakdown Costs and Volume dataset (daily,
decomposed by mechanism: thermal, voltage, inertia, largest-loss).

Why this exists:
  Found 2026-09-16 while investigating the regime-break test in
  71_regime_break_test.py: this dataset live-corroborates the detected
  October 2024 break (thermal constraint cost 1.72x higher after it,
  see results/71b_constraint_breakdown_oct2024.csv, a manual live probe).
  This script freezes the full history as an immutable raw archive, the
  same way every other source in this pipeline is frozen, rather than
  leaving the finding as a one-off unsaved API call.

Admissibility, checked 2026-09-16 (see docs/70_data_acquisition_register.md
and Projects/Dissertation-GB-BM/Report-Evidence-Map.md in the vault):
  This dataset has no publication-time field, only a settlement `Date`. A
  "cost" figure reports what was actually incurred on that date, an
  outcome, not a forecast. The SAME-DAY value is therefore NOT admissible
  as an h=48 feature, same reasoning that already excludes realised demand
  from the headline table. Only a LAGGED value (known before the forecast
  day begins) is admissible; 04_build_features.py::merge_thermal_constraint
  builds lag1d and lag7d versions into a sensitivity file, never the
  same-day value, and never into headline features.parquet.

Source: NESO Data Portal, "Constraint Breakdown Costs and Volume"
  (https://www.neso.energy/data-portal/constraint-breakdown), one CKAN
  resource per fiscal year, via datastore_search_sql.

Outputs:
  data/raw/constraint_breakdown/constraint_breakdown_2017-2027.csv (raw, immutable)
  results/72_constraint_breakdown_raw_manifest.csv (SHA-256 + row count + date range)
"""

import csv
import hashlib
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "constraint_breakdown"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

API = "https://api.neso.energy/api/3/action/datastore_search_sql"

# One CKAN resource per fiscal year (Apr-Mar), from the NESO Data Portal
# page, confirmed live 2026-09-16.
RESOURCES = {
    "2017-2018": "3651e9e3-52a8-46b6-a675-3a4c2aedc813",
    "2018-2019": "26af8438-1824-4436-9bbd-d397a9a517e2",
    "2019-2020": "c4d2be3a-4c05-4fac-be7e-56368ca46142",
    "2020-2021": "87088ac4-72d5-48ff-9ee1-f2a99e18277a",
    "2021-2022": "419337fb-f609-45e3-9097-798a41b4b3de",
    "2022-2023": "efb633ae-f6d7-444b-8759-449ac0539dd0",
    "2023-2024": "24d067d8-1328-452a-9720-21cb691e491e",
    "2024-2025": "748557ef-2bb3-41c0-8181-5f1a148c1ff4",
    "2025-2026": "6afe1c2b-6d70-4e76-8e74-0952b0a2beab",
    "2026-2027": "4136a8e2-07c5-4784-8096-28999447a16e",
}

COLS = [
    "Date", "Reducing largest loss cost", "Increasing system inertia cost",
    "Voltage constraints cost", "Thermal constraints cost",
    "Reducing largest loss volume", "Increasing system inertia volume",
    "Voltage constraints volume", "Thermal constraints volume",
]


def fetch_fy(rid: str) -> list[dict]:
    sql = f'SELECT * FROM "{rid}" ORDER BY "Date"'
    url = API + "?" + urllib.parse.urlencode({"sql": sql})
    with urllib.request.urlopen(url, timeout=120) as fh:
        import json
        d = json.load(fh)
    if not d.get("success"):
        raise RuntimeError(f"NESO API error for {rid}: {d.get('error')}")
    return d["result"]["records"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run():
    all_rows = []
    for fy, rid in RESOURCES.items():
        try:
            recs = fetch_fy(rid)
        except Exception as e:
            print(f"  {fy}: fetch failed ({e}); skipping")
            continue
        print(f"  {fy}: {len(recs)} rows")
        all_rows.extend(recs)

    df = pd.DataFrame(all_rows)
    df = df[COLS].drop_duplicates(subset=["Date"]).sort_values("Date")
    for c in COLS[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out_path = RAW_DIR / "constraint_breakdown_2017-2027.csv"
    if out_path.exists():
        print(f"\n{out_path.name} already exists, not overwritten "
              f"(raw extracts are immutable once downloaded).")
    else:
        df.to_csv(out_path, index=False)
        print(f"\nSaved {len(df)} rows to {out_path}")

    manifest_path = RESULTS / "72_constraint_breakdown_raw_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "rows", "date_min", "date_max",
                    "retrieved_at_utc", "source_url", "resource_ids"])
        w.writerow([out_path.name, sha256(out_path), len(df),
                    df["Date"].min(), df["Date"].max(),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "https://www.neso.energy/data-portal/constraint-breakdown",
                    ";".join(RESOURCES.values())])
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    run()
