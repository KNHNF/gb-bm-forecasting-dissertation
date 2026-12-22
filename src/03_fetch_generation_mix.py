"""
Fetch historical generation mix from Carbon Intensity API.

URL: https://api.carbonintensity.org.uk/generation/{from}/{to}

Returns fuel-type generation as % of mix per 30-min settlement period.
Covers GB from 2018 to present. No auth required.

We extract wind% (and optionally gas%, nuclear%, solar%) per SP,
then convert to MW using demand from script 02:
  wind_mw = (wind_perc / 100) * demand_mw

Fuel types in response: biomass, coal, imports, gas, nuclear, other,
                         hydro, solar, wind

Pulls 30 days per call. Expect ~5 minutes total run time.
"""

import requests
import pandas as pd
import time
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

# ---- CONFIG -------------------------------------------------------

START = date(2019, 1, 1)
END   = date(2026, 6, 29)

BASE_URL = "https://api.carbonintensity.org.uk/generation"
OUT_DIR  = Path(__file__).parent.parent / "data" / "raw" / "generation_mix"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SLEEP_SECONDS = 1.0   # Carbon Intensity API is public; be gentle
CHUNK_DAYS    = 30

# ---- FETCH --------------------------------------------------------

def fetch_chunk(from_dt: str, to_dt: str) -> list[dict]:
    url = f"{BASE_URL}/{from_dt}/{to_dt}"
    resp = requests.get(url, headers={"Accept": "application/json"}, timeout=60)
    resp.raise_for_status()
    return resp.json().get("data", [])


def parse_row(row: dict) -> dict | None:
    """Extract settlement date, period and key fuel percentages from one row."""
    # 'from' field is the start of the 30-min interval (UTC)
    from_str = row.get("from", "")
    if not from_str:
        return None
    dt = datetime.fromisoformat(from_str.replace("Z", "+00:00"))
    settlement_date = dt.date()
    # SP = floor(minutes_since_midnight / 30) + 1
    minutes = dt.hour * 60 + dt.minute
    sp = (minutes // 30) + 1

    mix = {item["fuel"]: item["perc"] for item in row.get("generationmix", [])}

    return {
        "settlementDate":   str(settlement_date),
        "settlementPeriod": sp,
        "wind_pct":         mix.get("wind",    0.0),
        "solar_pct":        mix.get("solar",   0.0),
        "gas_pct":          mix.get("gas",     0.0),
        "nuclear_pct":      mix.get("nuclear", 0.0),
        "imports_pct":      mix.get("imports", 0.0),
    }


def run():
    all_rows = []
    current = START

    while current <= END:
        chunk_end = min(current + timedelta(days=CHUNK_DAYS - 1), END)
        from_str = f"{current.isoformat()}T00:00Z"
        to_str   = f"{chunk_end.isoformat()}T23:30Z"

        print(f"Fetching {current} to {chunk_end} ...", end=" ", flush=True)
        try:
            raw = fetch_chunk(from_str, to_str)
            parsed = [parse_row(r) for r in raw]
            parsed = [r for r in parsed if r is not None]
            all_rows.extend(parsed)
            print(f"{len(parsed)} SPs")
        except Exception as e:
            print(f"ERROR: {e}")

        time.sleep(SLEEP_SECONDS)
        current += timedelta(days=CHUNK_DAYS)

    if not all_rows:
        print("No data fetched.")
        return

    df = pd.DataFrame(all_rows)

    # deduplicate (API sometimes returns boundary rows from adjacent chunks)
    df = df.drop_duplicates(subset=["settlementDate", "settlementPeriod"])
    df = df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)

    out_file = OUT_DIR / f"{START.isoformat()}_to_{END.isoformat()}.csv"
    df.to_csv(out_file, index=False)
    print(f"\nSaved {len(df)} rows to {out_file}")

    print("\n--- Sanity check ---")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
    print(f"\nWind range: {df['wind_pct'].min():.1f}% to {df['wind_pct'].max():.1f}%")
    print(f"Solar range: {df['solar_pct'].min():.1f}% to {df['solar_pct'].max():.1f}%")
    print(f"\nTotal SPs: {len(df)} (expect ~131,000)")
    print(f"Unique dates: {df['settlementDate'].nunique()} (expect ~2,740)")


if __name__ == "__main__":
    run()
