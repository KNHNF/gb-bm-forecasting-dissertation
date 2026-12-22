"""Fetch NESO's Daily Balancing Costs (Balancing Services Use of System,
BSUoS) dataset, item I87 on the vault's candidate list, a real NESO cost
series never audited in this dissertation. Settlement-period resolution
(48 SPs/day), decomposed into: Frequency Control, Positive Reserve,
Negative Reserve, Energy Imbalance, Constraints, Other. Distinct from
both the headline approx_cost_gbp target (a different Elexon-derived
construction, see 06_reconcile_target.py) and the Constraint Breakdown
dataset already used tonight (that one is daily-only and a narrower set
of physical categories; this one is settlement-period resolution and a
different cost taxonomy entirely, BSUoS is NESO's transmission-system
operating-cost recovery mechanism).

Admissibility not yet assessed here, same discipline as every other
source: this script only fetches and freezes the raw data with a
manifest. A same-day BSUoS cost figure reports what was actually
incurred (an outcome), so is presumptively NOT admissible for h=48 same
reasoning as every other realised-cost series in this pipeline; only a
lagged version would be a candidate feature, assessed in a follow-up
script if this data proves genuinely different/informative.

Source: NESO Data Portal, "Daily Balancing Costs (Balancing Services Use
of System)" (https://www.neso.energy/data-portal/daily-balancing-costs-
balancing-services-use-system), one CKAN resource per fiscal year, via
datastore_search_sql, resource IDs confirmed live 2026-09-17.

Outputs:
  data/raw/bsuos_daily_costs/bsuos_daily_costs_2018-2027.csv (raw, immutable)
  results/109_bsuos_raw_manifest.csv (SHA-256 + row count + date range)
"""

import csv
import hashlib
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "bsuos_daily_costs"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

API = "https://api.neso.energy/api/3/action/datastore_search_sql"

# One CKAN resource per fiscal year, from the NESO Data Portal page,
# confirmed live 2026-09-17. FY2018-19 is the earliest needed (covers
# Jan-Mar 2019, this dissertation's sample starts 2019-01-02).
RESOURCES = {
    "2018-2019": "2be31033-829f-4030-94d6-58f2fdf76312",
    "2019-2020": "723dd577-985b-4ceb-ab98-95a5df32584f",
    "2020-2021": "7bcd8e25-c148-4cdb-b46f-394f88b92db5",
    "2021-2022": "8d89e8ee-85d7-4395-813e-a9233b3bdb7c",
    "2022-2023": "2a48ee67-a7f5-4d29-b223-a92f1d289224",
    "2023-2024": "5eb3f06d-26ed-4e04-81a0-ce8c02ecd11e",
    "2024-2025": "527a5f40-942b-416b-99df-81a51c30d041",
    "2025-2026": "46183ba7-48df-4318-9b4b-06828348d46e",
    "2026-2027": "1d040751-f77f-4641-9130-d49f8cbfe54f",
}

COLS = ["SETT_DATE", "SETT_PERIOD", "Frequency Control", "Positive Reserve",
        "Negative Reserve", "Energy Imbalance", "Constraints", "Other"]


def fetch_fy(rid: str) -> list[dict]:
    sql = f'SELECT * FROM "{rid}" ORDER BY "SETT_DATE", "SETT_PERIOD"'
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
    missing_cols = [c for c in COLS if c not in df.columns]
    if missing_cols:
        raise RuntimeError(f"Expected columns missing from fetched data: {missing_cols}, "
                            f"actual columns: {df.columns.tolist()}")
    df = df[COLS].drop_duplicates(subset=["SETT_DATE", "SETT_PERIOD"]).sort_values(
        ["SETT_DATE", "SETT_PERIOD"])
    for c in COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["SETT_PERIOD"] = pd.to_numeric(df["SETT_PERIOD"], errors="coerce").astype("Int64")
    df["total_bsuos_cost"] = df[COLS[2:]].sum(axis=1)

    out_path = RAW_DIR / "bsuos_daily_costs_2018-2027.csv"
    if out_path.exists():
        print(f"\n{out_path.name} already exists, not overwritten "
              f"(raw extracts are immutable once downloaded).")
    else:
        df.to_csv(out_path, index=False)
        print(f"\nSaved {len(df)} rows to {out_path}")

    manifest_path = RESULTS / "109_bsuos_raw_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "rows", "date_min", "date_max",
                    "retrieved_at_utc", "source_url", "resource_ids"])
        w.writerow([out_path.name, sha256(out_path), len(df),
                    df["SETT_DATE"].min(), df["SETT_DATE"].max(),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "https://www.neso.energy/data-portal/daily-balancing-costs-balancing-services-use-system",
                    ";".join(RESOURCES.values())])
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    run()
