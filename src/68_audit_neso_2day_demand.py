"""Audit NESO's historic 2-day-ahead demand archive without changing model data."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "neso_2_14_demand" / "archive_14dayahead_neso_20260908.csv"
RESULTS = ROOT / "results"


def main() -> None:
    raw = pd.read_csv(RAW)
    required = {
        "DAYSAHEAD", "TARGETDATE", "FORECASTDEMAND", "CARDINALPOINT",
        "CP_TYPE", "CP_ST_TIME", "CP_END_TIME", "FORECAST_TIMESTAMP",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing required NESO columns: {sorted(missing)}")

    raw["target_date"] = pd.to_datetime(raw["TARGETDATE"], errors="coerce")
    raw["forecast_time_utc"] = pd.to_datetime(raw["FORECAST_TIMESTAMP"], utc=True, errors="coerce")
    d2 = raw.loc[raw["DAYSAHEAD"].eq(2)].copy()
    d2["target_start_utc"] = d2["target_date"].dt.tz_localize("Europe/London").dt.tz_convert("UTC")
    d2["lead_hours_to_target_start"] = (
        d2["target_start_utc"] - d2["forecast_time_utc"]
    ).dt.total_seconds() / 3600
    key = ["TARGETDATE", "CARDINALPOINT", "CP_TYPE", "CP_ST_TIME", "CP_END_TIME", "FORECAST_TIMESTAMP"]
    duplicate_rows = int(d2.duplicated(key, keep=False).sum())
    daily = d2.groupby("target_date").agg(
        rows=("FORECASTDEMAND", "size"),
        cardinal_points=("CARDINALPOINT", "nunique"),
        forecast_timestamps=("FORECAST_TIMESTAMP", "nunique"),
        min_lead_hours=("lead_hours_to_target_start", "min"),
        max_lead_hours=("lead_hours_to_target_start", "max"),
        missing_demand=("FORECASTDEMAND", lambda x: int(x.isna().sum())),
    ).reset_index()
    daily["passes_h48_start_rule"] = daily["min_lead_hours"] >= 24
    daily.to_csv(RESULTS / "68_neso_2day_demand_daily_audit.csv", index=False)

    summary = pd.DataFrame([{
        "raw_rows": len(raw),
        "d2_rows": len(d2),
        "first_target_date": d2["target_date"].min().date().isoformat(),
        "last_target_date": d2["target_date"].max().date().isoformat(),
        "days": d2["target_date"].nunique(),
        "min_lead_hours": d2["lead_hours_to_target_start"].min(),
        "d2_rows_failing_h48_start_rule": int((d2["lead_hours_to_target_start"] < 24).sum()),
        "duplicate_d2_rows_by_full_feature_key": duplicate_rows,
        "median_cardinal_points_per_day": daily["cardinal_points"].median(),
        "days_with_missing_demand": int((daily["missing_demand"] > 0).sum()),
        "days_failing_h48_start_rule": int((~daily["passes_h48_start_rule"]).sum()),
    }])
    summary.to_csv(RESULTS / "68_neso_2day_demand_audit_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Decision: this archive contains cardinal-point demand forecasts, not a full 48-period curve. It may support daily or cardinal-point-derived features only after a separate feature-design decision.")


if __name__ == "__main__":
    main()
