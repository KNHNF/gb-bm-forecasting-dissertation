"""Fetch the NESO Balancing Reserve Requirements Medium Term Forecast
(Archive), the raw source for the reserve sensitivity protocol
(Projects/Dissertation-GB-BM/Reserve-Sensitivity-Protocol.md in the vault).

Source: NESO Data Portal, CKAN resource fb2e0eea-b1c0-4ba3-a817-0561182a6e26
  (https://www.neso.energy/data-portal/balancing-reserve-auction-requirement-forecast/
  balancing_reserve_requirements_medium_term_forecast_archive)

Fields: Auction Date, Service Delivery Date, Service Window, Service window
  start/end time, Positive/Negative Balancing Reserve Requirement MW,
  Forecast produced on (date only, no intraday time, matching the
  register's finding), Forecast type.

Admissibility for h=48: "Forecast produced on" is date-level only, so this
is a conservative date-proven candidate, not exact-timestamp evidence, per
the protocol's own "Evidence that permits a sensitivity" section. This
script only downloads and freezes the raw archive; it does not build
features or run any model, per the protocol's execution boundary.

Outputs:
  data/raw/neso_reserve_requirements/reserve_archive_2024-2026.csv (raw, immutable)
  results/77_reserve_archive_raw_manifest.csv (provenance)
"""

import csv
import hashlib
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "neso_reserve_requirements"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

API = "https://api.neso.energy/api/3/action/datastore_search"
RESOURCE_ID = "fb2e0eea-b1c0-4ba3-a817-0561182a6e26"


def fetch_all(page: int = 20000) -> pd.DataFrame:
    recs, off = [], 0
    while True:
        url = API + "?" + urllib.parse.urlencode(
            {"resource_id": RESOURCE_ID, "limit": page, "offset": off})
        with urllib.request.urlopen(url, timeout=120) as fh:
            import json
            res = json.load(fh)["result"]
        recs += res["records"]
        print(f"  fetched {len(recs):,} rows so far")
        if len(res["records"]) < page:
            break
        off += page
    return pd.DataFrame(recs)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run():
    out_path = RAW_DIR / "reserve_archive_2024-2026.csv"
    if out_path.exists():
        print(f"{out_path.name} already exists, not overwritten "
              f"(raw extracts are immutable once downloaded).")
        df = pd.read_csv(out_path)
    else:
        print("Fetching NESO balancing reserve archive...")
        df = fetch_all()
        df = df.drop(columns=[c for c in df.columns if c == "_id"])
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")

    manifest_path = RESULTS / "77_reserve_archive_raw_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "rows", "date_min", "date_max",
                    "retrieved_at_utc", "source_url", "resource_id"])
        w.writerow([out_path.name, sha256(out_path), len(df),
                    df["Service Delivery Date"].min(), df["Service Delivery Date"].max(),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "https://www.neso.energy/data-portal/balancing-reserve-auction-requirement-forecast/"
                    "balancing_reserve_requirements_medium_term_forecast_archive",
                    RESOURCE_ID])
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    run()
