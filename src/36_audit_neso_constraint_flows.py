"""Audit NESO day-ahead constraint-flow snapshots before feature use."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "neso_constraint_flows" / "day_ahead_constraint_flows_limits.csv"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def load() -> pd.DataFrame:
    frame = pd.read_csv(RAW, encoding="utf-8-sig")
    frame["timestamp"] = pd.to_datetime(frame["Date (GMT/BST)"], format="mixed")
    frame["date"] = frame["timestamp"].dt.normalize()
    return frame.rename(columns={"Constraint Group": "constraint_group", "Limit (MW)": "limit_mw", "Flow (MW)": "flow_mw"})


def audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows = len(frame)
    exact_duplicate_rows = int(frame.duplicated().sum())
    deduplicated = frame.drop_duplicates()
    repeated_keys = deduplicated.duplicated(["constraint_group", "timestamp"], keep=False)
    repeated_key_rows = int(repeated_keys.sum())
    repeated_key_pairs = int(
        deduplicated.loc[repeated_keys]
        .groupby(["constraint_group", "timestamp"])
        .ngroups
    )
    daily = deduplicated.groupby("date").agg(
        records=("flow_mw", "size"), groups=("constraint_group", "nunique"),
        mean_abs_flow_mw=("flow_mw", lambda values: values.abs().mean()),
        mean_limit_mw=("limit_mw", "mean"),
    ).reset_index()
    holdout = pd.read_parquet(PROC / "neso_daily_model_holdout.parquet")
    covered = holdout[["date"]].merge(daily[["date"]], on="date", how="left", indicator=True)
    summary = pd.DataFrame([{
        "raw_rows": raw_rows, "date_min": frame.date.min().date().isoformat(),
        "date_max": frame.date.max().date().isoformat(), "constraint_groups": frame.constraint_group.nunique(),
        "exact_duplicate_rows": exact_duplicate_rows,
        "repeated_local_timestamp_rows_after_exact_dedup": repeated_key_rows,
        "repeated_local_timestamp_pairs_after_exact_dedup": repeated_key_pairs,
        "holdout_days": len(holdout),
        "holdout_days_covered": int((covered["_merge"] == "both").sum()),
    }])
    return summary, daily


def main() -> None:
    summary, daily = audit(load())
    summary.to_csv(RESULTS / "36_neso_constraint_flow_audit.csv", index=False)
    daily.to_parquet(PROC / "neso_constraint_flow_daily_audit.parquet", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
