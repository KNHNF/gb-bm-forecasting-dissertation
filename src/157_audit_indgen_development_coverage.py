"""Validate the first complete INDGEN development-quarter collection."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    """Return per-day coverage after enforcing source timing invariants."""
    data = frame.copy()
    data["delivery_date"] = pd.to_datetime(data["delivery_date"])
    data["publishTime"] = pd.to_datetime(data["publishTime"], utc=True)
    data["forecast_cutoff_utc"] = pd.to_datetime(data["forecast_cutoff_utc"], utc=True)
    if (data["publishTime"] > data["forecast_cutoff_utc"]).any():
        raise ValueError("INDGEN collection contains a post-cut-off value")
    if data.duplicated(["delivery_date", "boundary", "settlementPeriod"]).any():
        raise ValueError("INDGEN collection contains duplicate delivery-boundary-period records")
    daily = data.groupby("delivery_date").agg(
        rows=("boundary", "size"),
        boundaries=("boundary", "nunique"),
        settlement_periods=("settlementPeriod", "nunique"),
        latest_publish_time=("publishTime", "max"),
        earliest_publish_time=("publishTime", "min"),
        min_indicated_margin_mw=("indicatedMargin", "min"),
        max_indicated_margin_mw=("indicatedMargin", "max"),
    ).reset_index()
    return daily


def main() -> None:
    frame = pd.read_parquet(PROC / "indgen_h48_context_2024q1.parquet")
    daily = validate(frame)
    expected = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    missing = expected.difference(daily["delivery_date"])
    audit = pd.DataFrame([{
        "source": "Elexon INDGEN",
        "development_period": "2024-01-01 to 2024-03-31",
        "raw_rows": len(frame),
        "delivery_days": daily["delivery_date"].nunique(),
        "expected_days": len(expected),
        "missing_days": len(missing),
        "minimum_rows_per_day": int(daily["rows"].min()),
        "maximum_rows_per_day": int(daily["rows"].max()),
        "minimum_settlement_periods_per_day": int(daily["settlement_periods"].min()),
        "maximum_settlement_periods_per_day": int(daily["settlement_periods"].max()),
        "timing_status": "pass" if not len(missing) else "coverage gap",
        "coverage_status": "pass full-day" if daily["settlement_periods"].min() >= 48 else "partial settlement-period coverage",
    }])
    daily.to_parquet(PROC / "indgen_h48_context_development_2024q1.parquet", index=False)
    audit.to_csv(RESULTS / "157_indgen_development_coverage_audit.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
