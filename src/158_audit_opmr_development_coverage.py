"""Audit NESO daily OPMR coverage, revision selection and units in 2024."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
URL = "https://api.neso.energy/dataset/8e0c417f-ee54-4c8b-8ed2-0d64b042c6ed/resource/0eede912-8820-4c66-a58a-f7436d36b95f/download/csv_opmr_daily.csv"
VALUE_COLUMNS = [
    "Peak Demand Forecast", "Generator Availability", "Generation Availability Margin",
    "OPMR total", "National Surplus ", "Minimum Demand Forecast", "Negative Reserve",
]
OPTIONAL_COLUMNS = {"Negative Reserve"}


def select_as_of(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Keep the latest OPMR issue known before each delivery day begins."""
    data = frame.copy()
    data["Publish Date"] = pd.to_datetime(data["Publish Date"])
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.loc[data["Date"].between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    data = data.loc[data["Publish Date"] <= data["Date"] - pd.Timedelta(days=1)].copy()
    return data.sort_values("Publish Date").drop_duplicates("Date", keep="last").sort_values("Date")


def audit(selected: pd.DataFrame, start: str, end: str, digest: str) -> dict[str, object]:
    expected = pd.date_range(start, end, freq="D")
    missing = expected.difference(selected["Date"])
    absent_columns = [column for column in VALUE_COLUMNS if column not in selected]
    required_non_numeric = []
    missing_values = []
    for column in VALUE_COLUMNS:
        if column not in selected:
            continue
        missing_count = int(pd.to_numeric(selected[column], errors="coerce").isna().sum())
        if missing_count:
            missing_values.append(f"{column}: {missing_count}")
            if column not in OPTIONAL_COLUMNS:
                required_non_numeric.append(column)
    return {
        "source": "NESO daily OPMR",
        "development_period": f"{start} to {end}",
        "selected_rows": len(selected),
        "expected_days": len(expected),
        "missing_days": len(missing),
        "earliest_publish_date": selected["Publish Date"].min().date().isoformat(),
        "latest_publish_date": selected["Publish Date"].max().date().isoformat(),
        "absent_value_columns": ", ".join(absent_columns),
        "value_missing_counts": "; ".join(missing_values),
        "file_sha256": digest,
        "status": "pass core coverage and schema" if not len(missing) and not absent_columns and not required_non_numeric else "coverage or schema gap",
    }


def main() -> None:
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    content = response.content
    selected = select_as_of(pd.read_csv(BytesIO(content)), "2024-01-01", "2024-12-31")
    summary = pd.DataFrame([audit(selected, "2024-01-01", "2024-12-31", sha256(content).hexdigest())])
    summary.to_csv(RESULTS / "158_opmr_development_coverage_audit.csv", index=False)
    selected.to_parquet(ROOT / "data" / "processed" / "opmr_h48_context_development_2024.parquet", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
