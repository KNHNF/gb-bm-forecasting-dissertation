"""Guardrails for the h=48 operator-support feature experiments.

The feature experiments use only forecasts issued before the UTC start of
the delivery date. The latest 180 matched delivery dates are reserved for
one later final evaluation. Model and feature choices use the preceding 180
dates only.
"""

import pandas as pd


CALIBRATION_DAYS = 730
VALIDATION_DAYS = 180
FINAL_HOLDOUT_DAYS = 180


def delivery_cutoff_utc(dates: pd.Series) -> pd.Series:
    """Return the UTC start of each delivery date."""
    values = pd.to_datetime(dates, errors="raise")
    if getattr(values.dt, "tz", None) is None:
        return values.dt.tz_localize("UTC")
    return values.dt.tz_convert("UTC")


def assert_ex_ante(frame: pd.DataFrame, date_column: str,
                    timestamp_column: str, source_name: str) -> None:
    """Reject a source with missing or post-cutoff forecast timestamps."""
    if frame[timestamp_column].isna().any():
        raise ValueError(f"{source_name} has missing forecast timestamps.")
    timestamps = pd.to_datetime(frame[timestamp_column], utc=True, errors="raise")
    cutoff = delivery_cutoff_utc(frame[date_column])
    if not (timestamps < cutoff).all():
        invalid = int((timestamps >= cutoff).sum())
        raise ValueError(
            f"{source_name} has {invalid} forecasts at or after delivery start."
        )


def split_dates(dates, stage: str) -> pd.DatetimeIndex:
    """Return validation or reserved-final dates without overlap."""
    values = pd.DatetimeIndex(pd.to_datetime(pd.Index(dates).unique())).sort_values()
    minimum = CALIBRATION_DAYS + VALIDATION_DAYS + FINAL_HOLDOUT_DAYS
    if len(values) < minimum:
        raise ValueError(
            f"Need at least {minimum} matched dates for the protected split, "
            f"found {len(values)}."
        )
    if stage == "validation":
        return values[-(FINAL_HOLDOUT_DAYS + VALIDATION_DAYS):-FINAL_HOLDOUT_DAYS]
    if stage == "final":
        return values[-FINAL_HOLDOUT_DAYS:]
    raise ValueError("stage must be 'validation' or 'final'.")


def assert_unique_keys(frame: pd.DataFrame, keys: list[str], source_name: str) -> None:
    """Reject duplicate delivery keys before a feature join."""
    if frame.duplicated(keys).any():
        raise ValueError(f"{source_name} has duplicate delivery keys: {keys}.")
