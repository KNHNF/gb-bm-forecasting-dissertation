"""Validation-only settlement-period high-cost warning with forecast wind.

The warning marks the two highest-risk settlement periods per delivery date.
It is a forecast-support alert, not an automatic correction or dispatch rule.
The newest matched dates remain reserved for a later final test.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss
from xgboost import XGBClassifier


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ALERTS_PER_DAY = 2
RISK_QUANTILE = 0.95


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_model(positive_weight: float):
    classifier = XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=positive_weight,
        random_state=42, n_jobs=-1, objective="binary:logistic", eval_metric="logloss",
    )
    return CalibratedClassifierCV(classifier, method="sigmoid", cv=3)


def choose_alerts(frame: pd.DataFrame) -> pd.Series:
    """Flag exactly the two highest forecast-risk periods on each date."""
    ranks = frame.groupby("settlementDate")["risk_probability"].rank(
        method="first", ascending=False
    )
    return ranks <= ALERTS_PER_DAY


def run(stage: str, max_days: int | None) -> pd.DataFrame:
    sensitivity = load_module("127_ex_ante_wind_demand_h48_sensitivity.py", "sensitivity")
    lear = load_module("05_lear_baseline.py", "lear_baseline")
    contract = load_module("126_operator_support_contract.py", "contract")
    frame = sensitivity.load_matched_data(lear, contract)
    base_features = lear.admissible_features(frame, horizon=48)
    features = base_features + ["wind_forecast_mean_mw"]
    dates = pd.DatetimeIndex(frame["settlementDate"].unique()).sort_values()
    test_dates = contract.split_dates(dates, stage)
    if max_days is not None:
        test_dates = test_dates[:max_days]

    outputs = []
    for number, day in enumerate(test_dates, start=1):
        start = day - pd.Timedelta(days=contract.CALIBRATION_DAYS)
        train = frame[(frame["settlementDate"] >= start) & (frame["settlementDate"] < day)].copy()
        test = frame[frame["settlementDate"] == day].copy()
        threshold = float(train.loc[train[lear.TARGET] > 0, lear.TARGET].quantile(RISK_QUANTILE))
        train["actual_spike"] = (train[lear.TARGET] >= threshold).astype(int)
        test["actual_spike"] = (test[lear.TARGET] >= threshold).astype(int)
        if len(train) < 10_000 or train["actual_spike"].sum() == 0:
            raise ValueError(f"Insufficient spike examples before {day.date()}.")
        positive_weight = (len(train) - train["actual_spike"].sum()) / train["actual_spike"].sum()
        classifier = make_model(float(positive_weight))
        classifier.fit(train[features].to_numpy(dtype=float), train["actual_spike"].to_numpy(dtype=int))
        test["risk_probability"] = classifier.predict_proba(test[features].to_numpy(dtype=float))[:, 1]
        seasonal = train.groupby("settlementPeriod")["actual_spike"].mean()
        test["seasonal_probability"] = test["settlementPeriod"].map(seasonal).fillna(train["actual_spike"].mean())
        test["lag48_cost_score"] = test["approx_cost_gbp_lag48"].clip(lower=0)
        test["spike_threshold_gbp"] = threshold
        test["training_spike_rate"] = train["actual_spike"].mean()
        outputs.append(test[[
            "settlementDate", "settlementPeriod", lear.TARGET, "actual_spike",
            "risk_probability", "seasonal_probability", "lag48_cost_score",
            "spike_threshold_gbp", "training_spike_rate",
        ]])
        if number % 10 == 0:
            print(f"completed {number}/{len(test_dates)} dates", flush=True)
    return pd.concat(outputs, ignore_index=True)


def evaluate(predictions: pd.DataFrame) -> pd.DataFrame:
    """Score ranking, calibration and the fixed two-alert daily policy."""
    output = predictions.copy()
    output["alert"] = choose_alerts(output)
    actual = output["actual_spike"].to_numpy(dtype=int)
    alerts = output["alert"].to_numpy(dtype=bool)
    true_positive = int((alerts & (actual == 1)).sum())
    false_positive = int((alerts & (actual == 0)).sum())
    false_negative = int((~alerts & (actual == 1)).sum())
    return pd.DataFrame([{
        "n_periods": len(output), "n_dates": output["settlementDate"].nunique(),
        "n_spikes": int(actual.sum()), "average_precision_model": average_precision_score(actual, output["risk_probability"]),
        "average_precision_seasonal": average_precision_score(actual, output["seasonal_probability"]),
        "average_precision_lag48_cost": average_precision_score(actual, output["lag48_cost_score"]),
        "prevalence_baseline_average_precision": float(actual.mean()),
        "brier_score_model": brier_score_loss(actual, output["risk_probability"]),
        "alerts": int(alerts.sum()), "true_positives": true_positive,
        "false_positives": false_positive, "false_negatives": false_negative,
        "precision_at_two_alerts_per_day": true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0,
        "recall_at_two_alerts_per_day": true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0,
    }]), output


def main(stage: str, max_days: int | None) -> None:
    predictions = run(stage, max_days)
    metrics, labelled = evaluate(predictions)
    suffix = f"{stage}_{'smoke' if max_days is not None else 'full'}"
    labelled.to_csv(RESULTS / f"130_wind_spike_warning_h48_{suffix}_predictions.csv", index=False)
    metrics.to_csv(RESULTS / f"130_wind_spike_warning_h48_{suffix}_metrics.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    parser.add_argument("--max-days", type=int, default=None)
    arguments = parser.parse_args()
    main(arguments.stage, arguments.max_days)
