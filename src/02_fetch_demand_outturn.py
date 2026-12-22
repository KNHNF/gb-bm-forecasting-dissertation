"""
Fetch demand outturn from BMRS API (dataset: FUELINST).

Endpoint: GET /generation/outturn
Returns system demand in MW at 5-minute intervals.
We take the mean of the 6 readings per 30-minute settlement period.

Note: /demand/outturn/stream ignores date parameters and only returns
recent data. FUELINST is the correct endpoint for historical demand.

Used as a FEATURE (lagged 24h or 48h) rather than the target.
Historical day-ahead demand forecasts are not available via BMRS v2,
so lagged actual demand is the standard substitute. Stated in methodology.

Pulls one day at a time. Expect ~25 minutes total run time.
"""

import requests
import pandas as pd
import time
from datetime import date, timedelta
from pathlib import Path

# ---- CONFIG -------------------------------------------------------

START = date(2019, 1, 1)
END   = date(2026, 6, 29)

BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1"
OUT_DIR  = Path(__file__).parent.parent / "data" / "raw" / "demand_outturn"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SLEEP_SECONDS = 0.5

# ---- FETCH --------------------------------------------------------

def fetch_one_day(d: date) -> list[dict]:
    from_str = f"{d.isoformat()}T00:00Z"
    to_str   = f"{d.isoformat()}T23:59Z"
    url = f"{BASE_URL}/generation/outturn"
    resp = requests.get(url, params={
        "from": from_str,
        "to":   to_str,
        "format": "json"
    }, timeout=60)
    resp.raise_for_status()
    return resp.json().get("data", [])


def aggregate_to_sp(rows: list[dict], d: date) -> list[dict]:
    """Average 5-min demand into 30-min settlement periods."""
    if not rows:
        return []
    df = pd.DataFrame(rows)
    df["startTime"] = pd.to_datetime(df["startTime"], utc=True)
    # SP = floor(minutes_since_midnight / 30) + 1
    minutes = df["startTime"].dt.hour * 60 + df["startTime"].dt.minute
    df["settlementPeriod"] = (minutes // 30) + 1
    df["settlementDate"] = str(d)
    agg = (df.groupby(["settlementDate", "settlementPeriod"])["demand"]
             .mean()
             .round(0)
             .astype(int)
             .reset_index()
             .rename(columns={"demand": "demand_mw"}))
    return agg.to_dict("records")


def run():
    all_rows = []
    current = START
    errors = 0

    while current <= END:
        try:
            raw = fetch_one_day(current)
            agg = aggregate_to_sp(raw, current)
            all_rows.extend(agg)
            if current.day == 1:
                print(f"  {current} ... {len(agg)} SPs")
        except Exception as e:
            print(f"  ERROR {current}: {e}")
            errors += 1

        time.sleep(SLEEP_SECONDS)
        current += timedelta(days=1)

    if not all_rows:
        print("No data fetched.")
        return

    df = pd.DataFrame(all_rows)
    df = df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)

    out_file = OUT_DIR / f"{START.isoformat()}_to_{END.isoformat()}.csv"
    df.to_csv(out_file, index=False)
    print(f"\nSaved {len(df)} rows to {out_file}")
    if errors:
        print(f"Errors on {errors} days — check output above")

    print("\n--- Sanity check ---")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
    print(f"\nLast 3 rows:")
    print(df.tail(3).to_string(index=False))
    print(f"\nDemand range: {df['demand_mw'].min()} MW to {df['demand_mw'].max()} MW")
    print(f"Expected: ~15,000 MW (summer nights) to ~45,000 MW (winter peaks)")
    print(f"\nTotal SPs: {len(df)} (expect ~131,000 for 2019-2026)")
    print(f"Unique dates: {df['settlementDate'].nunique()} (expect ~2,740)")


if __name__ == "__main__":
    run()
