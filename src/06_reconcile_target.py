"""
Validate the modelling target against NESO published balancing cost.

Why this exists:
  The target approx_cost_gbp is constructed in 01_fetch_system_prices.py as
      totalAcceptedOfferVolume * systemBuyPrice
    + |totalAcceptedBidVolume| * systemSellPrice
  i.e. gross accepted BM volume valued at the cashout (imbalance) price.
  Since single pricing (whole sample) SBP == SSP, so this is
  gross accepted BM volume * cashout price. That is a PROXY: it is not the
  true per-action balancing cost (which would value each acceptance at its
  own bid/offer price from BOALF/BOD), and NESO publishes no single "BM cost"
  line. This script quantifies how good the proxy is by reconciling it, day
  by day and year by year, against NESO's published Daily Balancing Costs
  (the official total balancing spend, broken down by service component).

What it does:
  1. Pulls NESO Daily Balancing Costs (settlement-period resolution) for the
     fiscal years spanning the DISEBSP sample, via the NESO CKAN datastore.
  2. Aggregates NESO cost to a daily total and keeps the component split.
  3. Aggregates the DISEBSP proxy to a daily total.
  4. Reports annual ratio (proxy / NESO total) and daily rank/level
     correlation, overall and per year.
  5. Saves the joined daily series so the report can use NESO daily cost as a
     validation (or alternative) target for the day-ahead aggregate task.

Outputs:
  data/processed/neso_daily_cost.parquet   (NESO daily total + components)
  data/processed/target_reconciliation.parquet (daily proxy vs NESO)
  results/06_target_reconciliation.csv     (annual ratios + correlations)

Note: read-only public data; no credentials. Resource ids are the NESO
Data Portal "Daily Balancing Costs" CSVs, one per fiscal year.
"""

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SYS_PRICES = ROOT / "data" / "raw" / "system_prices" / "2019-01-01_to_2026-06-29.csv"

# NESO Daily Balancing Costs, one resource per fiscal year (Apr-Mar).
# Covers the DISEBSP sample (2019-01 .. 2026-06).
NESO_RESOURCES = {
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

API = "https://api.neso.energy/api/3/action/datastore_search"
ID_COLS = {"_id", "SETT_DATE", "SETT_PERIOD"}


def fetch_resource(rid: str, page: int = 20000) -> pd.DataFrame:
    """Page through one CKAN datastore resource into a DataFrame."""
    recs, off = [], 0
    while True:
        url = f"{API}?resource_id={rid}&limit={page}&offset={off}"
        with urllib.request.urlopen(url, timeout=120) as fh:
            res = json.load(fh)["result"]
        recs += res["records"]
        if len(res["records"]) < page:
            break
        off += page
        time.sleep(0.2)
    return pd.DataFrame(recs)


def load_neso() -> pd.DataFrame:
    """Pull every fiscal year, sum numeric components to a period total."""
    frames = []
    for fy, rid in NESO_RESOURCES.items():
        try:
            df = fetch_resource(rid)
        except Exception as e:
            print(f"  {fy}: fetch failed ({e}); skipping")
            continue
        if df.empty:
            print(f"  {fy}: empty; skipping")
            continue
        comp = [c for c in df.columns if c not in ID_COLS]
        for c in comp:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["neso_total"] = df[comp].sum(axis=1)
        df["SETT_DATE"] = pd.to_datetime(df["SETT_DATE"])
        df["fy"] = fy
        keep = ["SETT_DATE", "SETT_PERIOD", "neso_total", "fy"] + comp
        frames.append(df[keep])
        print(f"  {fy}: {len(df)} periods, "
              f"total £{df['neso_total'].sum() / 1e9:.2f}bn")
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["SETT_DATE", "SETT_PERIOD"])


def daily_proxy() -> pd.DataFrame:
    px = pd.read_csv(SYS_PRICES, parse_dates=["settlementDate"])
    d = (px.groupby("settlementDate")["approx_cost_gbp"].sum()
         .rename("proxy_daily").reset_index()
         .rename(columns={"settlementDate": "date"}))
    return d


def reconcile(neso: pd.DataFrame, proxy: pd.DataFrame) -> pd.DataFrame:
    neso_daily = (neso.groupby("SETT_DATE")["neso_total"].sum()
                  .rename("neso_daily").reset_index()
                  .rename(columns={"SETT_DATE": "date"}))
    j = proxy.merge(neso_daily, on="date", how="inner").sort_values("date")
    j["year"] = j["date"].dt.year
    return j


def report(j: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grp = list(j.groupby("year")) + [("ALL", j)]
    for year, g in grp:
        proxy_sum = g["proxy_daily"].sum()
        neso_sum = g["neso_daily"].sum()
        rows.append({
            "period": year,
            "days": len(g),
            "proxy_bn": proxy_sum / 1e9,
            "neso_bn": neso_sum / 1e9,
            "ratio": proxy_sum / neso_sum if neso_sum else np.nan,
            "pearson": g["proxy_daily"].corr(g["neso_daily"]),
            "spearman": g["proxy_daily"].corr(g["neso_daily"], method="spearman"),
        })
    out = pd.DataFrame(rows)
    print("\n--- Target reconciliation: proxy vs NESO daily balancing cost ---")
    print(out.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    return out


def run():
    print("Pulling NESO Daily Balancing Costs ...")
    neso = load_neso()

    # Freeze an immutable, dated raw snapshot (operating rule 1 in
    # docs/70_data_acquisition_register.md: raw extracts are immutable once
    # downloaded). This script previously re-pulled the live NESO feed on
    # every run with no snapshot, so a report-cited reconciliation figure
    # would silently drift as NESO's in-progress fiscal year accrues more
    # days. Never overwrite an existing dated snapshot.
    snap_dir = ROOT / "data" / "raw" / "neso_daily_balancing_costs"
    snap_dir.mkdir(parents=True, exist_ok=True)
    from datetime import date
    snap_path = snap_dir / f"snapshot_{date.today().isoformat()}.parquet"
    if not snap_path.exists():
        neso.to_parquet(snap_path, index=False)
        print(f"Froze raw snapshot: {snap_path.name} ({len(neso)} periods)")
    else:
        print(f"Snapshot {snap_path.name} already exists, not overwritten")

    neso.to_parquet(PROC / "neso_daily_cost.parquet", index=False)
    print(f"Saved {len(neso)} NESO periods to neso_daily_cost.parquet")

    proxy = daily_proxy()
    j = reconcile(neso, proxy)
    j.to_parquet(PROC / "target_reconciliation.parquet", index=False)

    out = report(j)
    out.to_csv(RESULTS / "06_target_reconciliation.csv", index=False)
    print(f"\nSaved reconciliation to {RESULTS / '06_target_reconciliation.csv'}")


if __name__ == "__main__":
    run()
