"""Fetch Elexon indicative BM cashflows (EBOCF) per unit and total them by unit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.elexon.co.uk/bmrs/api/v1/balancing/settlement/indicative/cashflows/all"
# The 779 scored development days fall inside this window.
DAYS = pd.date_range("2023-07-02", "2025-09-27")


def fetch(job):
    day, side = job
    for attempt in range(4):
        try:
            r = requests.get(f"{BASE}/{side}/{day:%Y-%m-%d}", timeout=90)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
    rows = pd.DataFrame(r.json()["data"])
    if rows.empty:
        raise ValueError(f"no {side} cashflows for {day:%Y-%m-%d}")
    out = rows.groupby("bmUnit", as_index=False)["totalCashflow"].sum()
    return out.assign(side=side, date=day)


if __name__ == "__main__":
    out = ROOT / "data" / "raw" / "bm_cashflows" / "daily_unit_cashflows.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(d, s) for d in DAYS for s in ("bid", "offer")]
    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(fetch, jobs))
    pd.concat(frames).to_csv(out, index=False)
    print(len(DAYS), "days written to", out)
