"""Development-only calendar-priority test for the frozen proxy spike warning."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
ALERTS_PER_DAY = 2


def add_calendar_flag(predictions: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    event_keys = registry[["settlementDate", "settlementPeriod"]].drop_duplicates()
    event_keys["settlementDate"] = pd.to_datetime(event_keys["settlementDate"])
    output = predictions.copy()
    output["settlementDate"] = pd.to_datetime(output["settlementDate"])
    output = output.merge(event_keys.assign(calendar_event=True), how="left", on=["settlementDate", "settlementPeriod"])
    output["calendar_event"] = output["calendar_event"].eq(True)
    return output


def calendar_priority_alerts(frame: pd.DataFrame) -> pd.Series:
    """Give pre-known calendar periods priority within the fixed two-alert budget."""
    ordered = frame.sort_values(
        ["settlementDate", "calendar_event", "risk_probability", "settlementPeriod"],
        ascending=[True, False, False, True],
    )
    selected = ordered.groupby("settlementDate").head(ALERTS_PER_DAY).index
    return frame.index.isin(selected)


def metrics(frame: pd.DataFrame, alert_column: str, score: pd.Series) -> dict:
    actual = frame["actual_spike"].astype(int)
    alerts = frame[alert_column].astype(bool)
    tp = int((alerts & actual.eq(1)).sum())
    fp = int((alerts & actual.eq(0)).sum())
    fn = int((~alerts & actual.eq(1)).sum())
    return {
        "average_precision": average_precision_score(actual, score),
        "alerts": int(alerts.sum()), "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def main() -> None:
    predictions = pd.read_csv(RESULTS / "130_wind_spike_warning_h48_validation_full_predictions.csv")
    registry = pd.read_parquet(PROC / "event_registry_calendar_settlement_periods.parquet")
    frame = add_calendar_flag(predictions, registry)
    frame["baseline_alert"] = frame["alert"].astype(bool)
    frame["calendar_priority_alert"] = calendar_priority_alerts(frame)
    # The ordinal score tests a pre-specified review-priority policy, not a retrained model.
    frame["calendar_priority_score"] = frame["calendar_event"].astype(int) + frame["risk_probability"]
    rows = [
        {"policy": "frozen_baseline", **metrics(frame, "baseline_alert", frame["risk_probability"])},
        {"policy": "calendar_priority_sensitivity", **metrics(frame, "calendar_priority_alert", frame["calendar_priority_score"])},
    ]
    output = pd.DataFrame(rows)
    output["n_calendar_periods"] = int(frame["calendar_event"].sum())
    output["n_calendar_dates"] = int(frame.loc[frame["calendar_event"], "settlementDate"].nunique())
    output.to_csv(RESULTS / "139_calendar_event_warning_sensitivity.csv", index=False)
    frame.to_csv(RESULTS / "139_calendar_event_warning_predictions.csv", index=False)
    print(output.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))


if __name__ == "__main__":
    main()
