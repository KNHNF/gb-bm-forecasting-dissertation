"""Append-only logger for a fixed, non-operational prospective trial.

The logger accepts a precomputed daily forecast file, verifies the frozen
two-alert rule and records it. It never fetches data, retrains a model,
changes an alert threshold or sends any operational instruction.
"""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
REQUIRED_COLUMNS = [
    "settlementDate", "settlementPeriod", "point_forecast_gbp", "risk_probability",
    "forecast_cutoff_utc", "captured_at_utc", "source_manifest_sha256", "model_version",
]
ALERTS_PER_DAY = 2


def validate_trial_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate one delivery day and derive its frozen top-two warnings."""
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    work = frame[REQUIRED_COLUMNS].copy()
    work["settlementDate"] = pd.to_datetime(work["settlementDate"], errors="raise")
    for column in ["forecast_cutoff_utc", "captured_at_utc"]:
        work[column] = pd.to_datetime(work[column], errors="raise", utc=True)
    work["settlementPeriod"] = pd.to_numeric(work["settlementPeriod"], errors="raise")
    for column in ["point_forecast_gbp", "risk_probability"]:
        work[column] = pd.to_numeric(work[column], errors="raise")
    if work["settlementDate"].nunique() != 1:
        raise ValueError("A prospective input must contain exactly one delivery date.")
    for column in ["forecast_cutoff_utc", "captured_at_utc", "source_manifest_sha256", "model_version"]:
        if work[column].nunique() != 1 or work[column].isna().any():
            raise ValueError(f"{column} must contain one non-missing value for the delivery date.")
    if work["source_manifest_sha256"].astype(str).str.strip().eq("").any():
        raise ValueError("source_manifest_sha256 must not be empty.")
    delivery_start = work["settlementDate"].iloc[0].tz_localize("UTC")
    expected_cutoff = delivery_start
    if work["forecast_cutoff_utc"].iloc[0] != expected_cutoff:
        raise ValueError("forecast_cutoff_utc must equal midnight UTC at the start of delivery day.")
    if (work["captured_at_utc"] < work["forecast_cutoff_utc"]).any():
        raise ValueError("Forecast snapshot must be captured at or after its stated cutoff.")
    if work.duplicated(["settlementDate", "settlementPeriod"]).any():
        raise ValueError("Duplicate settlement-period keys are not allowed.")
    if work[["point_forecast_gbp", "risk_probability"]].isna().any().any():
        raise ValueError("Forecast and risk values must be present.")
    if ((work["risk_probability"] < 0) | (work["risk_probability"] > 1)).any():
        raise ValueError("Risk probabilities must lie between zero and one.")
    ranks = work["risk_probability"].rank(method="first", ascending=False)
    work["spike_warning"] = ranks <= ALERTS_PER_DAY
    work["trial_mode"] = "prospective_read_only"
    return work.sort_values("settlementPeriod").reset_index(drop=True)


def append_trial(frame: pd.DataFrame, log_path: Path) -> None:
    """Append one delivery day and reject any accidental overwrite."""
    if log_path.exists():
        existing = pd.read_csv(log_path, parse_dates=["settlementDate"])
        date = frame["settlementDate"].iloc[0]
        if (existing["settlementDate"] == date).any():
            raise ValueError(f"A trial record already exists for {date.date()}.")
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(log_path, index=False)


def main(input_path: Path, log_path: Path, dry_run: bool) -> None:
    validated = validate_trial_input(pd.read_csv(input_path))
    if not dry_run:
        append_trial(validated, log_path)
    print(validated.to_string(index=False))
    print("Dry run only." if dry_run else f"Appended {len(validated)} rows to {log_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--log", type=Path, default=RESULTS / "prospective_trial_log.csv")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(args.input, args.log, args.dry_run)
