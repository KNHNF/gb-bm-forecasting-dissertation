"""
Fetch system prices from BMRS API (dataset: DISEBSP).

Gives per settlement period (30-min blocks, 48 per day):
  - systemBuyPrice / systemSellPrice (£/MWh)
  - netImbalanceVolume (MWh) — the most important predictor
  - totalAcceptedOfferVolume / totalAcceptedBidVolume (MWh)

These two fields are used to approximate the target variable:
  approx_cost = (totalAcceptedOfferVolume * systemBuyPrice)
              + (abs(totalAcceptedBidVolume) * systemSellPrice)

Run this script first. It pulls one week as a test.
Once you confirm the output looks right, change START/END dates
to pull the full history (2019-01-01 to today).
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
OUT_DIR  = Path(__file__).parent.parent / "data" / "raw" / "system_prices"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SLEEP_SECONDS = 0.5   # pause between requests to avoid being rate-limited

# ---- FETCH --------------------------------------------------------

def fetch_one_day(d: date) -> list[dict]:
    url = f"{BASE_URL}/balancing/settlement/system-prices/{d.isoformat()}"
    resp = requests.get(url, params={"format": "json"}, timeout=30)
    resp.raise_for_status()
    return resp.json().get("data", [])


def run():
    all_rows = []
    current = START

    while current <= END:
        print(f"Fetching {current} ...", end=" ")
        try:
            rows = fetch_one_day(current)
            for row in rows:
                all_rows.append(row)
            print(f"{len(rows)} rows")
        except Exception as e:
            print(f"ERROR: {e}")

        time.sleep(SLEEP_SECONDS)
        current += timedelta(days=1)

    if not all_rows:
        print("No data fetched. Check your internet connection or the dates.")
        return

    df = pd.DataFrame(all_rows)

    # compute approximate BM cost per settlement period
    df["approx_cost_gbp"] = (
        df["totalAcceptedOfferVolume"] * df["systemBuyPrice"]
        + df["totalAcceptedBidVolume"].abs() * df["systemSellPrice"]
    )

    # save
    out_file = OUT_DIR / f"{START.isoformat()}_to_{END.isoformat()}.csv"
    df.to_csv(out_file, index=False)
    print(f"\nSaved {len(df)} rows to {out_file}")

    # sanity check
    print("\n--- Sanity check ---")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    print(df[["settlementDate", "settlementPeriod", "systemBuyPrice",
              "netImbalanceVolume", "approx_cost_gbp"]].head(3).to_string(index=False))

    total_cost = df["approx_cost_gbp"].sum()
    n_days = (END - START).days + 1
    print(f"\nTotal approx cost over {n_days} days: £{total_cost:,.0f}")
    print(f"Daily average: £{total_cost / n_days:,.0f}")
    print(f"Expected ballpark: £3M-£8M per day (based on NESO annual ~£2.4bn / 365)")


if __name__ == "__main__":
    run()
