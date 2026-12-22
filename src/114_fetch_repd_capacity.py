"""Fetch DESNZ's Renewable Energy Planning Database (REPD) quarterly
extract, item #103 on the vault's refreshed candidate list: a genuine
structural proxy for cumulative installed wind capacity growth over
time. Every other sensitivity tested this session operates at daily or
settlement-period resolution and explains within-year or persistent-
state variation (seasonality, regimes); this is different, a slow,
multi-year structural driver that could explain WHY the underlying cost
level has been rising 2021-2026, the same wind-capacity-outpacing-
transmission-capacity mechanism already established via web research
and the thermal-constraint correlation growth (src/87).

Project-level records with an "Operational" (commissioning) date and
"Installed Capacity (MWelec)", filterable to Wind Onshore/Offshore.
Real, free, official UK government dataset (DESNZ, formerly BEIS),
quarterly extract, no API key needed.

Admissibility: a project's operational/commissioning date is public
knowledge well before that date (planning permission, grid connection
agreements, construction schedules are all public months to years in
advance), so a cumulative-capacity-as-of-date feature lagged by even a
conservative 90 days is safely admissible for h=48, unlike every
same-day realised-outcome series tested tonight.

Source: DESNZ Renewable Energy Planning Database quarterly extract
(https://www.gov.uk/government/publications/renewable-energy-planning-
database-quarterly-extract), Q2 2026 extract, confirmed live 2026-09-17.

Outputs:
  data/raw/repd_capacity/repd_q2_2026.csv (raw, immutable)
  data/processed/cumulative_wind_capacity_daily.csv (derived daily series)
  results/114_repd_raw_manifest.csv
"""

import csv
import hashlib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "repd_capacity"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

URL = "https://assets.publishing.service.gov.uk/media/6a6cbdc00c36759b5ccaa305/REPD_Publication_Q2_2026.csv"
OUT_PATH = RAW_DIR / "repd_q2_2026.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run():
    if OUT_PATH.exists():
        print(f"{OUT_PATH.name} already exists, not overwritten "
              f"(raw extracts are immutable once downloaded).")
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as fh:
            data = fh.read()
        OUT_PATH.write_bytes(data)
        print(f"Saved {len(data):,} bytes to {OUT_PATH}")

    df = pd.read_csv(OUT_PATH, encoding="latin1", low_memory=False)
    print(f"Loaded {len(df):,} project records")

    manifest_path = RESULTS / "114_repd_raw_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "rows", "retrieved_at_utc", "source_url"])
        w.writerow([OUT_PATH.name, sha256(OUT_PATH), len(df),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"), URL])
    print(f"Saved manifest to {manifest_path}")

    # Derived daily cumulative wind capacity, admissible construction:
    # each project's Operational date is when it started contributing
    # capacity, summed cumulatively over time. Not a same-day feature
    # by construction, will be lagged again before any model use.
    wind = df[
        (df["Technology Type"].isin(["Wind Onshore", "Wind Offshore"]))
        & (df["Development Status (short)"] == "Operational")
        & df["Operational"].notna()
    ].copy()
    wind["operational_date"] = pd.to_datetime(wind["Operational"], format="%d/%m/%Y", errors="coerce")
    wind = wind.dropna(subset=["operational_date"])
    wind["capacity_mw"] = pd.to_numeric(wind["Installed Capacity (MWelec)"], errors="coerce")
    wind = wind.dropna(subset=["capacity_mw"])
    print(f"Matched {len(wind):,} operational wind projects with valid dates and capacity, "
          f"{wind['operational_date'].min().date()} to {wind['operational_date'].max().date()}")

    daily_additions = wind.groupby(["operational_date", "Technology Type"])["capacity_mw"].sum().unstack(fill_value=0)
    full_range = pd.date_range("2015-01-01", "2026-09-01", freq="D")
    daily_additions = daily_additions.reindex(full_range, fill_value=0)
    cumulative = daily_additions.cumsum()
    cumulative.index.name = "date"
    cumulative["total_wind_capacity_mw"] = cumulative.sum(axis=1)
    cumulative = cumulative.reset_index()

    out_path = PROC / "cumulative_wind_capacity_daily.csv"
    cumulative.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(cumulative[cumulative["date"].isin(
        [pd.Timestamp("2019-01-01"), pd.Timestamp("2021-01-01"),
         pd.Timestamp("2023-01-01"), pd.Timestamp("2026-01-01")])].to_string(index=False))


if __name__ == "__main__":
    run()
