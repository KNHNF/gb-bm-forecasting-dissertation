"""Aggregate audited NESO day-ahead constraint-flow snapshots to daily features."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "neso_constraint_flows" / "day_ahead_constraint_flows_limits.csv"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(RAW, encoding="utf-8-sig").rename(columns={"Constraint Group": "constraint_group", "Limit (MW)": "limit_mw", "Flow (MW)": "flow_mw"})
    frame["timestamp"] = pd.to_datetime(frame["Date (GMT/BST)"], format="mixed")
    raw_rows = len(frame)
    frame = frame.drop_duplicates().copy()
    exact_duplicate_rows_removed = raw_rows - len(frame)
    repeated_local_timestamp_rows = int(frame.duplicated(["constraint_group", "timestamp"], keep=False).sum())
    repeated_local_timestamp_pairs = int(
        frame.loc[frame.duplicated(["constraint_group", "timestamp"], keep=False)]
        .groupby(["constraint_group", "timestamp"])
        .ngroups
    )
    frame["date"] = frame["timestamp"].dt.normalize()
    frame["abs_flow_mw"] = frame["flow_mw"].abs()
    frame["utilisation"] = frame["abs_flow_mw"] / frame["limit_mw"].abs()
    frame["utilisation"] = frame["utilisation"].replace([np.inf, -np.inf], np.nan)
    daily = frame.groupby("date").agg(
        constraint_flow_mean_abs_mw=("abs_flow_mw", "mean"),
        constraint_flow_max_abs_mw=("abs_flow_mw", "max"),
        constraint_limit_mean_mw=("limit_mw", "mean"),
        constraint_utilisation_mean=("utilisation", "mean"),
        constraint_utilisation_max=("utilisation", "max"),
        constraint_boundary_count=("constraint_group", "nunique"),
    ).reset_index()
    audit = pd.DataFrame([{
        "raw_rows": raw_rows,
        "exact_duplicate_rows_removed": exact_duplicate_rows_removed,
        "rows_after_exact_dedup": len(frame),
        "repeated_local_timestamp_rows_retained": repeated_local_timestamp_rows,
        "repeated_local_timestamp_pairs_retained": repeated_local_timestamp_pairs,
        "daily_rows": len(daily),
        "date_min": daily.date.min().date().isoformat(),
        "date_max": daily.date.max().date().isoformat(),
    }])
    return daily, audit


def main() -> None:
    daily, audit = build()
    daily.to_parquet(PROC / "neso_day_ahead_constraint_features.parquet", index=False)
    audit.to_csv(RESULTS / "37_neso_constraint_feature_audit.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
