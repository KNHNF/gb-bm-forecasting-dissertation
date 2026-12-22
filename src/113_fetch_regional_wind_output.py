"""Fetch NESO's regional metered wind output dataset (item E50 on the
vault's candidate list): Scottish Wind Output vs England/Wales Wind
Output, settlement-period resolution, distinct from the single
national wind_mw already in headline features.parquet.

Why this exists: the dominant thermal-constraint-cost driver already
established tonight (src/87, src/89, src/96/97, src/105) is specifically
a Scotland-to-England transmission bottleneck (wind generation
concentrated in Scotland, demand concentrated in England, limited
transmission capacity between them). A REGIONAL wind split can test
that mechanism more directly than the single national total: it is not
the absolute level of wind that should predict constraint cost, but the
SCOTTISH SHARE of total wind (relatively more Scottish wind for the same
national total plausibly means more constraint activity).

Source: NESO Data Portal, "Monthly Operational Metered Wind Output"
(https://www.neso.energy/data-portal/monthly-operational-metered-wind-
output), one CKAN resource per fiscal year, via datastore_search_sql,
resource IDs confirmed live 2026-09-17.

Outputs:
  data/raw/regional_wind/regional_wind_2018-2027.csv (raw, immutable)
  results/113_regional_wind_raw_manifest.csv (SHA-256 + row count + date range)
"""

import csv
import hashlib
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "regional_wind"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

API = "https://api.neso.energy/api/3/action/datastore_search_sql"

RESOURCES = {
    "2018-2019": "bf03c648-98d8-40f3-b5d9-e174cb2c1f81",
    "2019-2020": "c36868d9-9d43-47ce-ac3e-de69f0bb6222",
    "2020-2021": "043d5423-f877-4d28-864e-210dc68711d4",
    "2021-2022": "e5df03f3-a25b-4df4-a95c-8a709815924b",
    "2022-2023": "f732e9bb-b573-46a7-8767-3affbbb29b45",
    "2023-2024": "c47155bc-71b8-4b0a-aba3-0e2d1295daea",
    "2024-2025": "3ac8c742-d601-4b6c-9779-e69cea94e134",
    "2025-2026": "7622b040-977a-45a6-924e-f158df6c29f0",
    "2026-2027": "c9bc94c4-6d8c-49ff-afff-67c0030bec05",
}

COLS = ["Sett_Date", "Sett_Period", "Scottish Wind Output", "England/Wales Wind Output", "Total"]


def fetch_fy(rid: str) -> list[dict]:
    sql = f'SELECT * FROM "{rid}" ORDER BY "Sett_Date", "Sett_Period"'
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
        raise RuntimeError(f"Expected columns missing: {missing_cols}, actual: {df.columns.tolist()}")
    df = df[COLS].drop_duplicates(subset=["Sett_Date", "Sett_Period"]).sort_values(
        ["Sett_Date", "Sett_Period"])
    for c in COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Sett_Period"] = pd.to_numeric(df["Sett_Period"], errors="coerce").astype("Int64")
    df["scottish_wind_share"] = df["Scottish Wind Output"] / df["Total"]

    out_path = RAW_DIR / "regional_wind_2018-2027.csv"
    if out_path.exists():
        print(f"\n{out_path.name} already exists, not overwritten "
              f"(raw extracts are immutable once downloaded).")
    else:
        df.to_csv(out_path, index=False)
        print(f"\nSaved {len(df)} rows to {out_path}")

    manifest_path = RESULTS / "113_regional_wind_raw_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "rows", "date_min", "date_max",
                    "retrieved_at_utc", "source_url", "resource_ids"])
        w.writerow([out_path.name, sha256(out_path), len(df),
                    df["Sett_Date"].min(), df["Sett_Date"].max(),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "https://www.neso.energy/data-portal/monthly-operational-metered-wind-output",
                    ";".join(RESOURCES.values())])
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    run()
