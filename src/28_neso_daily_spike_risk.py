"""Evaluate ex-ante daily cost-spike alerts from existing point forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
PREDICTIONS = PROC / "neso_daily_model_holdout.parquet"
RISK_OUT = PROC / "neso_daily_spike_risk_holdout.parquet"
METRICS_OUT = RESULTS / "28_neso_daily_spike_risk_metrics.csv"
CALIBRATION_ROWS = 730
SPIKE_QUANTILE = 0.90


def score_alerts(actual_spike: np.ndarray, predicted_alert: np.ndarray, name: str) -> dict:
    true_positive = int(np.sum(actual_spike & predicted_alert))
    false_positive = int(np.sum(~actual_spike & predicted_alert))
    false_negative = int(np.sum(actual_spike & ~predicted_alert))
    true_negative = int(np.sum(~actual_spike & ~predicted_alert))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    false_alarm_rate = false_positive / (false_positive + true_negative) if false_positive + true_negative else 0.0
    return {
        "model": name,
        "n_days": len(actual_spike),
        "actual_spike_days": int(np.sum(actual_spike)),
        "alert_days": int(np.sum(predicted_alert)),
        "true_positive_days": true_positive,
        "false_positive_days": false_positive,
        "false_negative_days": false_negative,
        "precision": precision,
        "recall": recall,
        "false_alarm_rate": false_alarm_rate,
    }


def build_risk_frame(features: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    usable = features.loc[features["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    thresholds = []
    for date in predictions["date"]:
        train = usable.loc[usable["date"] < date, "neso_daily_cost_gbp"].tail(CALIBRATION_ROWS)
        thresholds.append(train.quantile(SPIKE_QUANTILE))
    risk = predictions.copy()
    risk["spike_threshold_gbp"] = thresholds
    risk["actual_spike"] = risk["actual_neso_daily_cost_gbp"] > risk["spike_threshold_gbp"]
    risk["xgb_alert"] = risk["pred_xgb"] > risk["spike_threshold_gbp"]
    risk["lag1_alert"] = risk["baseline_lag1_gbp"] > risk["spike_threshold_gbp"]
    return risk


def evaluate(risk: pd.DataFrame) -> pd.DataFrame:
    actual = risk["actual_spike"].to_numpy(dtype=bool)
    return pd.DataFrame([
        score_alerts(actual, risk["xgb_alert"].to_numpy(dtype=bool), "xgb_point_alert"),
        score_alerts(actual, risk["lag1_alert"].to_numpy(dtype=bool), "lag1_point_alert"),
    ])


def main() -> None:
    risk = build_risk_frame(pd.read_parquet(FEATURES), pd.read_parquet(PREDICTIONS))
    metrics = evaluate(risk)
    risk.to_parquet(RISK_OUT, index=False)
    metrics.to_csv(METRICS_OUT, index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
