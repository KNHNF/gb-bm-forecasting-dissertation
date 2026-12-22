"""Fetch a realised daily GB temperature series (ERA5-based reanalysis,
not a forecast), for a lagged demand-proxy feature.

Why realised, not forecast: the earlier weather-forecast-vintage audit
(docs/72_weather_forecast_vintage_audit.md) ruled out a forecast-vintage
feature on coverage grounds (archive starts ~2024-03). A REALISED
temperature series has no such limit, reanalysis archives cover decades.
Same-day realised temperature is not admissible for h=48 (an outcome, not
a forecast, same reasoning already applied to demand and thermal
constraint cost). A LAGGED realised temperature (yesterday's, or last
week's) is legitimately admissible: temperature is strongly
day-to-day autocorrelated, so yesterday's value is informative about
today's regime, known with certainty before the forecast day begins.

Source: Open-Meteo Historical Weather API (ERA5/ERA5-Land reanalysis),
one representative central-England coordinate (52.5, -1.5), a documented
simplification, not a demand-weighted national average.

Outputs:
  data/raw/temperature/central_england_daily_2019-2026.csv (raw, immutable)
  results/84_temperature_raw_manifest.csv (provenance)
"""

import csv
import hashlib
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "temperature"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

LAT, LON = 52.5, -1.5
START, END = "2019-01-01", "2026-06-29"
API = "https://archive-api.open-meteo.com/v1/archive"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run():
    out_path = RAW_DIR / "central_england_daily_2019-2026.csv"
    if out_path.exists():
        print(f"{out_path.name} already exists, not overwritten.")
        df = pd.read_csv(out_path)
    else:
        url = API + "?" + urllib.parse.urlencode({
            "latitude": LAT, "longitude": LON, "start_date": START, "end_date": END,
            "daily": "temperature_2m_mean,temperature_2m_min,temperature_2m_max",
            "timezone": "UTC",
        })
        with urllib.request.urlopen(url, timeout=60) as fh:
            import json
            d = json.load(fh)
        df = pd.DataFrame(d["daily"])
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")

    manifest_path = RESULTS / "84_temperature_raw_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "rows", "date_min", "date_max",
                    "retrieved_at_utc", "source", "lat", "lon"])
        w.writerow([out_path.name, sha256(out_path), len(df),
                    df["time"].min(), df["time"].max(),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "Open-Meteo Historical Weather API (ERA5/ERA5-Land reanalysis)",
                    LAT, LON])
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    run()
