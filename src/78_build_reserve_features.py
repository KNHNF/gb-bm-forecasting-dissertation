"""Build the five fixed reserve summary features from the raw archive,
exactly as specified in the Reserve Sensitivity Protocol
(Projects/Dissertation-GB-BM/Reserve-Sensitivity-Protocol.md), no more.

Admissibility rule: "Forecast produced on" is date-level only (no intraday
time). For each (Service Delivery Date, Service Window), keep only records
where Forecast produced on <= Service Delivery Date - 1 calendar day
(known before the forecast day begins, the same day-ahead admissibility
rule used for every other h=48 feature in this pipeline). Where more than
one such record exists for the same delivery date/window, keep the latest
qualifying "Forecast produced on" (the most information-rich forecast
still known in time), a defined, pre-specified rule, not chosen by
inspecting results.

Reserve MW is defined as Positive + Negative Balancing Reserve Requirement
MW, summed per service window (total reserve procurement), then the five
fixed daily summaries are computed exactly as named in the protocol:
daily mean, min, max, range (max-min), and the count of published service
windows for that date.

Output: data/processed/reserve_daily_features.parquet
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "neso_reserve_requirements" / "reserve_archive_2024-2026.csv"
PROC = ROOT / "data" / "processed"


def run():
    df = pd.read_csv(RAW)
    df["Service Delivery Date"] = pd.to_datetime(df["Service Delivery Date"])
    df["Forecast produced on"] = pd.to_datetime(df["Forecast produced on"])
    df["reserve_mw"] = (df["Positive Balancing Reserve Requirement MW"]
                         + df["Negative Balancing Reserve Requirement MW"])

    cutoff = df["Service Delivery Date"] - pd.Timedelta(days=1)
    admissible = df[df["Forecast produced on"] <= cutoff].copy()
    print(f"Raw rows: {len(df):,}. Admissible (produced by D-1): {len(admissible):,}.")

    # keep the latest qualifying forecast per (delivery date, service window)
    admissible = admissible.sort_values("Forecast produced on")
    admissible = admissible.drop_duplicates(
        subset=["Service Delivery Date", "Service Window"], keep="last")

    daily = admissible.groupby("Service Delivery Date")["reserve_mw"].agg(
        reserve_mw_mean="mean",
        reserve_mw_min="min",
        reserve_mw_max="max",
        reserve_mw_window_count="count",
    ).reset_index()
    daily["reserve_mw_range"] = daily["reserve_mw_max"] - daily["reserve_mw_min"]
    daily = daily.rename(columns={"Service Delivery Date": "settlementDate"})
    daily = daily[["settlementDate", "reserve_mw_mean", "reserve_mw_min",
                    "reserve_mw_max", "reserve_mw_range", "reserve_mw_window_count"]]

    out = PROC / "reserve_daily_features.parquet"
    daily.to_parquet(out, index=False)
    print(f"Saved {len(daily)} daily rows to {out}")
    print(f"Date range: {daily['settlementDate'].min().date()} to {daily['settlementDate'].max().date()}")
    print(daily.describe().to_string())


if __name__ == "__main__":
    run()
