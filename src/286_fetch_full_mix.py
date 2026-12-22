"""Fetch the full half-hourly GB generation mix (all nine fuels), 2019 to 2025."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "generation_mix_full" / "half_hourly_2019_2025.csv"


def fetch(start):
    end = min(start + pd.Timedelta(days=30), pd.Timestamp("2026-01-01"))
    url = f"https://api.carbonintensity.org.uk/generation/{start:%Y-%m-%dT%H:%MZ}/{end:%Y-%m-%dT%H:%MZ}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
    return [{"from": x["from"], **{g["fuel"]: g["perc"] for g in x["generationmix"]}} for x in r.json()["data"]]


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        rows = [row for part in pool.map(fetch, pd.date_range("2019-01-01", "2025-12-31", freq="30D")) for row in part]
    d = pd.DataFrame(rows).drop_duplicates("from")
    d = d[d["from"].str[:4].between("2019", "2025")]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    print(len(d), "half hours of", 7 * 365 * 48 + 2 * 48)
