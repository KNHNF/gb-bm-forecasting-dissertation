"""Prepare hourly-aggregated GB BM data in epftoolbox's expected format,
for a side benchmark against their canonical reference DNN. Deliberately
NOT the headline h=48 (30-minute settlement period) task: their DNN class
is hourly-only, this aggregation changes the resolution of the problem,
stated explicitly rather than presented as a like-for-like comparison to
the dissertation's own headline models.

Output format: datetime index, column 1 = Price (hourly approx_cost_gbp,
summed from the two settlement periods per hour), columns 2+ = Exogenous
1/2 (hourly demand_mw, wind_mw, averaged).
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
EPF_DATASETS = ROOT / "tools" / "epftoolbox_datasets"
EPF_DATASETS.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    df["hour"] = (df["settlementPeriod"] - 1) // 2
    df["datetime"] = df["settlementDate"] + pd.to_timedelta(df["hour"], unit="h")

    hourly = df.groupby("datetime").agg(
        Price=("approx_cost_gbp", "sum"),
        Exogenous_1=("demand_mw", "mean"),
        Exogenous_2=("wind_mw", "mean"),
    ).rename(columns={"Exogenous_1": "Exogenous 1", "Exogenous_2": "Exogenous 2"})

    full_range = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    n_before = len(hourly)
    hourly = hourly.reindex(full_range)
    n_missing = hourly["Price"].isna().sum()
    # epftoolbox's DNN code requires a strictly gap-free hourly index (no
    # NaNs at all); a bounded interpolate left a handful of gaps too long
    # to bridge, so fully close them (interpolate with no limit, then
    # ffill/bfill any remaining edge gaps) rather than drop rows and leave
    # holes in the index their lag-construction code cannot tolerate.
    hourly = hourly.interpolate(limit_direction="both").ffill().bfill()
    print(f"Hourly rows before reindex: {n_before:,}, after: {len(hourly):,}, "
          f"{n_missing} originally missing, fully closed")

    print(f"Hourly rows: {len(hourly):,}, {hourly.index.min()} to {hourly.index.max()}")
    print(hourly.describe())

    out_path = EPF_DATASETS / "GB_BM.csv"
    hourly.to_csv(out_path, index_label="datetime")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
