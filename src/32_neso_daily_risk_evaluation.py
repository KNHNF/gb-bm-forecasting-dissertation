"""Evaluate the fixed NESO daily spike-risk probability backtest."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
INPUT = PROC / "neso_daily_risk_holdout.parquet"
METRICS = RESULTS / "32_neso_daily_risk_metrics.csv"
CALIBRATION = RESULTS / "32_neso_daily_risk_calibration.csv"


def alert_metrics(actual: pd.Series, alert: pd.Series, name: str) -> dict:
    true_positive = int((actual & alert).sum())
    false_positive = int((~actual & alert).sum())
    false_negative = int((actual & ~alert).sum())
    true_negative = int((~actual & ~alert).sum())
    return {
        "model": name, "n_days": len(actual), "alert_days": int(alert.sum()),
        "true_positive_days": true_positive, "false_positive_days": false_positive,
        "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0,
        "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0,
        "false_alarm_rate": false_positive / (false_positive + true_negative) if false_positive + true_negative else 0.0,
    }


def evaluate(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    actual = frame["actual_spike"].astype(bool)
    risk_alert = frame["risk_alert_at_50pct"].astype(bool)
    point_alert = frame["point_forecast_alert"].astype(bool)
    rows = [
        alert_metrics(actual, risk_alert, "risk_xgb_at_50pct"),
        alert_metrics(actual, point_alert, "point_xgb_alert"),
    ]
    for row in rows:
        probability = frame["risk_probability_xgb"] if row["model"] == "risk_xgb_at_50pct" else frame["risk_probability_base_rate"]
        row["average_precision"] = average_precision_score(actual, probability)
        row["brier_score"] = brier_score_loss(actual, probability)
    binned = frame.assign(bin=pd.cut(frame["risk_probability_xgb"], bins=[-0.001, .2, .4, .6, .8, 1.0]))
    calibration = binned.groupby("bin", observed=True).agg(
        n_days=("actual_spike", "size"), mean_predicted_risk=("risk_probability_xgb", "mean"),
        observed_spike_rate=("actual_spike", "mean"),
    ).reset_index()
    calibration["bin"] = calibration["bin"].astype(str)
    return pd.DataFrame(rows), calibration


def main() -> None:
    metrics, calibration = evaluate(pd.read_parquet(INPUT))
    metrics.to_csv(METRICS, index=False)
    calibration.to_csv(CALIBRATION, index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(calibration.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
