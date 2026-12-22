"""Build an audited daily NESO balancing-cost target from the cached source."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SOURCE = PROC / "neso_daily_cost.parquet"
TARGET = PROC / "neso_daily_target.parquet"
AUDIT = RESULTS / "14_neso_daily_target_audit.csv"

COMPONENTS = [
    "Energy Imbalance",
    "Frequency Control",
    "Positive Reserve",
    "Constraints",
    "Negative Reserve",
    "Other",
]


def build_daily_target(periods: pd.DataFrame) -> pd.DataFrame:
    required = {"SETT_DATE", "SETT_PERIOD", "neso_total", "fy", *COMPONENTS}
    missing = required.difference(periods.columns)
    if missing:
        raise ValueError(f"NESO source missing columns: {sorted(missing)}")

    frame = periods.copy()
    frame["SETT_DATE"] = pd.to_datetime(frame["SETT_DATE"])
    if frame.duplicated(["SETT_DATE", "SETT_PERIOD"]).any():
        raise ValueError("NESO source has duplicate settlement periods")

    component_sum = frame[COMPONENTS].sum(axis=1)
    if not np.allclose(component_sum, frame["neso_total"], rtol=0, atol=1e-6):
        raise ValueError("NESO component sum does not equal neso_total")

    daily = frame.groupby("SETT_DATE", as_index=False).agg(
        neso_daily_cost_gbp=("neso_total", "sum"),
        settlement_periods=("SETT_PERIOD", "count"),
        fiscal_year=("fy", "first"),
        **{f"neso_{name.lower().replace(' ', '_')}_gbp": (name, "sum")
           for name in COMPONENTS},
    ).rename(columns={"SETT_DATE": "date"})
    daily["is_complete_settlement_day"] = daily["settlement_periods"].isin([46, 48, 50])
    daily["target_definition"] = "sum_of_neso_daily_balancing_cost_components"
    daily["source_dataset"] = "NESO Daily Balancing Costs"
    return daily.sort_values("date").reset_index(drop=True)


def audit(daily: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "rows": len(daily),
        "date_min": daily["date"].min().date().isoformat(),
        "date_max": daily["date"].max().date().isoformat(),
        "duplicate_dates": int(daily["date"].duplicated().sum()),
        "total_cost_gbp": daily["neso_daily_cost_gbp"].sum(),
        "component_total_abs_tolerance_gbp": 1e-6,
        "days_with_nonstandard_period_count": int(
            (~daily["is_complete_settlement_day"]).sum()
        ),
    }])


def main() -> None:
    periods = pd.read_parquet(SOURCE)
    daily = build_daily_target(periods)
    report = audit(daily)
    daily.to_parquet(TARGET, index=False)
    report.to_csv(AUDIT, index=False)
    print(report.to_string(index=False))
    print(f"Saved {TARGET}")
    print(f"Saved {AUDIT}")


if __name__ == "__main__":
    main()
