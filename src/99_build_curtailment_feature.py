"""Build the lagged monthly curtailment feature from wastedwind.energy's
data (src/98). Same-month value is inadmissible (the month isn't over
yet, its total isn't known); only the PRECEDING calendar month's total
is known with certainty for every day of the current month.

Output: data/processed/features_sensitivity_curtailment.parquet
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "wastedwind_curtailment" / "monthly_2019-2026.csv"


def main():
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])

    cw = pd.read_csv(RAW)
    # each row is one (year, month); the value becomes admissible from the
    # 1st of the FOLLOWING month, since that's when the prior month's
    # total is actually known and published
    cw["month_end"] = pd.to_datetime(dict(year=cw["year"], month=cw["month"], day=1)) + pd.offsets.MonthEnd(0)
    cw["admissible_from"] = cw["month_end"] + pd.Timedelta(days=1)
    cw = cw[["admissible_from", "bidCost", "bidVolumeMWh", "turnUpCost", "turnUpVolume"]].rename(
        columns={"bidCost": "curtailment_bid_cost_lag1m", "bidVolumeMWh": "curtailment_bid_volume_lag1m",
                 "turnUpCost": "curtailment_turnup_cost_lag1m", "turnUpVolume": "curtailment_turnup_volume_lag1m"})
    cw = cw.sort_values("admissible_from")

    # merge_asof: for each settlementDate, take the most recent month whose
    # total became admissible on or before that date (a step function,
    # flat within each calendar month, changes on the 1st).
    base_sorted = base.sort_values("settlementDate")
    merged = pd.merge_asof(base_sorted, cw, left_on="settlementDate", right_on="admissible_from", direction="backward")
    merged = merged.drop(columns=["admissible_from"])

    out = PROC / "features_sensitivity_curtailment.parquet"
    merged.to_parquet(out, index=False)
    matched = merged["curtailment_bid_cost_lag1m"].notna().sum()
    print(f"Saved {len(merged)} rows x {len(merged.columns)} cols to {out}")
    print(f"curtailment_bid_cost_lag1m: non-null on {matched:,}/{len(merged):,} SP rows "
          f"({100*matched/len(merged):.1f}%)")
    print(f"Date range with feature present: "
          f"{merged.loc[merged['curtailment_bid_cost_lag1m'].notna(), 'settlementDate'].min()} to "
          f"{merged.loc[merged['curtailment_bid_cost_lag1m'].notna(), 'settlementDate'].max()}")


if __name__ == "__main__":
    main()
