"""Combine audited quarterly h=48 daily-context pulls into a development table."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
INPUTS = [PROCESSED / f"daily_h48_context_2024q{quarter}.parquet" for quarter in range(1, 5)]
OUTPUT = PROCESSED / "daily_h48_context_development_2024.parquet"
AUDIT = ROOT / "results" / "150_daily_h48_context_development_audit.csv"


def validate(context: pd.DataFrame) -> None:
    dates = pd.to_datetime(context["delivery_date"])
    cutoffs = pd.to_datetime(context["forecast_cutoff_utc"], utc=True)
    if context["delivery_date"].duplicated().any():
        raise ValueError("duplicate delivery dates")
    if len(context) != 366 or dates.min() != pd.Timestamp("2024-01-01") or dates.max() != pd.Timestamp("2024-12-31"):
        raise ValueError("development table must cover every 2024 delivery day")
    if not (cutoffs.dt.date == (dates - pd.Timedelta(days=1)).dt.date).all():
        raise ValueError("forecast cut-off is not D-1 for every delivery day")
    row_columns = [column for column in context if column.endswith("_rows")]
    if not context[row_columns].gt(0).all().all():
        raise ValueError("at least one source has missing delivery-day coverage")
    for column in [column for column in context if column.endswith("_publish_time")]:
        published = pd.to_datetime(context[column], utc=True)
        if not (published <= cutoffs).all():
            raise ValueError(f"late publication detected in {column}")


def main() -> None:
    missing = [path for path in INPUTS if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing quarterly input: {missing}")
    context = pd.concat([pd.read_parquet(path) for path in INPUTS], ignore_index=True)
    context = context.sort_values("delivery_date").reset_index(drop=True)
    validate(context)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    context.to_parquet(OUTPUT, index=False)
    audit = pd.DataFrame(
        [{
            "rows": len(context),
            "start": context["delivery_date"].min(),
            "end": context["delivery_date"].max(),
            "sources": ", ".join(column.removesuffix("_rows") for column in context if column.endswith("_rows")),
            "coverage_minimum": context[[column for column in context if column.endswith("_rows")]].gt(0).mean().min(),
            "status": "pass",
        }]
    )
    audit.to_csv(AUDIT, index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
