"""Build a daily admissible feature from the raw REMIT outage archive
(src/110), item I94 on the vault's candidate list, now that the raw
message-level data is fetched (475,891 records, 2,737 days).

Construction, stated honestly, not hidden:
1. Deduplicate by mrid (a single physical outage event gets republished
   multiple times as revisionNumber increases while it evolves). Keep
   only each mrid's LATEST revision, using the full archive's final
   knowledge of each event, not a strict point-in-time reconstruction
   (a real simplification: a fully rigorous version would reconstruct
   what was known as of each day D using only messages with
   publishTime < D, this version instead uses each event's final,
   settled record, then lags the resulting daily aggregate by 1 day).
2. For each day D, sum unavailableCapacity (MW) across all events whose
   [eventStartTime, eventEndTime] interval covers D.
3. Lag the resulting daily total by 1 day before merging into the
   feature set, a conservative admissibility choice: planned outages
   are required by REMIT to be notified well in advance, but unplanned/
   forced outages can be reported same-day, so even a 1-day lag is not
   perfectly leak-free for the unplanned subset. Stated as a limitation.

Also builds a fuel-type-specific view (Fossil Gas, matching the
already-established thermal-constraint theme) as a secondary feature,
not just the all-fuel total.

Inputs:  data/raw/remit_outages/remit_outages_2019-2026.jsonl
Outputs: data/processed/remit_daily_unavailable_capacity.csv
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "remit_outages" / "remit_outages_2019-2026.jsonl"
PROC = ROOT / "data" / "processed"


def main():
    records = []
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    df = pd.DataFrame(records)
    print(f"Loaded {len(df):,} raw records")

    df["revisionNumber"] = pd.to_numeric(df["revisionNumber"], errors="coerce").fillna(0)
    df = df.sort_values("revisionNumber").drop_duplicates(subset="mrid", keep="last")
    print(f"After dedup by mrid (latest revision only): {len(df):,} unique events")

    df["eventStartTime"] = pd.to_datetime(df["eventStartTime"], errors="coerce", utc=True)
    df["eventEndTime"] = pd.to_datetime(df["eventEndTime"], errors="coerce", utc=True)
    df["unavailableCapacity"] = pd.to_numeric(df["unavailableCapacity"], errors="coerce")
    df = df.dropna(subset=["eventStartTime", "eventEndTime", "unavailableCapacity"])
    df = df[df["eventEndTime"] >= df["eventStartTime"]]
    print(f"After dropping invalid/missing time or capacity fields: {len(df):,} events")

    # REMIT uses sentinel placeholder dates for indefinite/unknown-duration
    # events (2099-12-31 as "until further notice", 1970-01-01 as an
    # unknown start), confirmed 2026-09-17 by inspecting the raw archive
    # (max eventEndTime was literally 2099-12-31). Excluding events over 2
    # years duration: these behave as an effectively constant offset over
    # any realistic window, not a time-varying signal, and including the
    # sentinel dates directly would silently extend the daily series to
    # the year 2051.
    dur_days = (df["eventEndTime"] - df["eventStartTime"]).dt.total_seconds() / 86400
    n_excluded = (dur_days > 730).sum()
    df = df[dur_days <= 730]
    print(f"Excluded {n_excluded:,} events with duration > 2 years "
          f"(likely sentinel/placeholder dates or permanent-retirement notices, "
          f"not a time-varying signal): {len(df):,} events remain")

    # Restrict to this dissertation's own sample window, not the full
    # archive's date range (which still extends slightly beyond due to
    # real long-but-under-2-year events near the edges).
    SAMPLE_START = pd.Timestamp("2019-01-01", tz="UTC")
    SAMPLE_END = pd.Timestamp("2026-06-29", tz="UTC")
    full_range = pd.date_range(SAMPLE_START, SAMPLE_END, freq="D", tz="UTC")
    print(f"Building daily series {SAMPLE_START.date()} to {SAMPLE_END.date()} ({len(full_range)} days)")

    all_fuel = pd.Series(0.0, index=full_range)
    gas_fuel = pd.Series(0.0, index=full_range)
    nuclear_fuel = pd.Series(0.0, index=full_range)
    is_gas = df["fuelType"] == "Fossil Gas" if "fuelType" in df.columns else pd.Series(False, index=df.index)
    is_nuclear = df["fuelType"] == "Nuclear" if "fuelType" in df.columns else pd.Series(False, index=df.index)

    for day in full_range:
        day_end = day + pd.Timedelta(days=1)
        covering = (df["eventStartTime"] < day_end) & (df["eventEndTime"] >= day)
        all_fuel.loc[day] = df.loc[covering, "unavailableCapacity"].sum()
        gas_fuel.loc[day] = df.loc[covering & is_gas, "unavailableCapacity"].sum()
        nuclear_fuel.loc[day] = df.loc[covering & is_nuclear, "unavailableCapacity"].sum()

    daily = pd.DataFrame({
        "date": full_range.tz_localize(None),
        "remit_unavailable_mw_all": all_fuel.to_numpy(),
        "remit_unavailable_mw_gas": gas_fuel.to_numpy(),
        "remit_unavailable_mw_nuclear": nuclear_fuel.to_numpy(),
    })
    out_path = PROC / "remit_daily_unavailable_capacity.csv"
    daily.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(daily.describe().to_string())


if __name__ == "__main__":
    main()
