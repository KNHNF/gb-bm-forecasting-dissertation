"""Audit NESO's historic day-ahead wind archive for leakage-safe use."""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESOURCE_ID = "7524ec65-f782-4258-aaf8-5b926c17b966"
API = "https://api.neso.energy/api/3/action/datastore_search"
OUT = PROC / "neso_day_ahead_wind_ex_ante.parquet"
AUDIT = RESULTS / "16_neso_day_ahead_wind_audit.csv"


def fetch_all(page_size: int = 20_000) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode({"resource_id": RESOURCE_ID, "limit": page_size, "offset": offset})
        with urllib.request.urlopen(f"{API}?{query}", timeout=120) as response:
            batch = json.load(response)["result"]["records"]
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
        time.sleep(0.2)
    return pd.DataFrame(rows)


def select_ex_ante(records: pd.DataFrame) -> pd.DataFrame:
    required = {"Date", "Settlement_period", "Incentive_forecast", "Capacity", "Forecast_Timestamp"}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"wind archive missing columns: {sorted(missing)}")

    frame = records.copy()
    frame["date"] = pd.to_datetime(frame["Date"]).dt.normalize()
    frame["forecast_timestamp_utc"] = pd.to_datetime(frame["Forecast_Timestamp"], utc=True)
    frame["forecast_cutoff_utc"] = frame["date"].dt.tz_localize("UTC")
    frame["available_at_cutoff"] = frame["forecast_timestamp_utc"] < frame["forecast_cutoff_utc"]
    eligible = frame.loc[frame["available_at_cutoff"]].copy()
    eligible = eligible.sort_values("forecast_timestamp_utc").drop_duplicates(
        ["date", "Settlement_period"], keep="last"
    )
    return eligible


def daily_features(eligible: pd.DataFrame) -> pd.DataFrame:
    daily = eligible.groupby("date", as_index=False).agg(
        wind_forecast_mean_mw=("Incentive_forecast", "mean"),
        wind_forecast_peak_mw=("Incentive_forecast", "max"),
        wind_capacity_mean_mw=("Capacity", "mean"),
        settlement_periods=("Settlement_period", "count"),
        forecast_timestamp_used=("forecast_timestamp_utc", "max"),
    )
    daily["is_complete_settlement_day"] = daily["settlement_periods"].isin([46, 48, 50])
    return daily


def main() -> None:
    raw = fetch_all()
    eligible = select_ex_ante(raw)
    daily = daily_features(eligible)
    daily.to_parquet(OUT, index=False)
    audit = pd.DataFrame([{
        "resource_id": RESOURCE_ID,
        "raw_rows": len(raw),
        "eligible_rows": len(eligible),
        "eligible_share": len(eligible) / len(raw) if len(raw) else 0,
        "daily_rows": len(daily),
        "date_min": daily["date"].min().date().isoformat() if len(daily) else None,
        "date_max": daily["date"].max().date().isoformat() if len(daily) else None,
        "complete_days": int(daily["is_complete_settlement_day"].sum()),
    }])
    audit.to_csv(AUDIT, index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
