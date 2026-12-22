"""Validation-only h=48 settlement-period high-cost risk warnings.

For each next-day settlement period, estimate whether the DISEBSP proxy cost
will be in the upper 5% of positive costs in the preceding 730 days. The newest
180 days are reserved for one later final test. Default stage: development validation.
"""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from xgboost import XGBClassifier

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CALIB_DAYS, VALID_DAYS, RESERVED_FINAL_DAYS, RISK_QUANTILE = 730, 180, 180, 0.95


def load_lear():
    spec = importlib.util.spec_from_file_location("lear", ROOT / "src" / "05_lear_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model(positive_weight):
    base = XGBClassifier(n_estimators=180, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=positive_weight, random_state=42, n_jobs=-1,
        objective="binary:logistic", eval_metric="logloss")
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def load_data():
    lear = load_lear()
    frame = pd.read_parquet(PROC / "features.parquet")
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    features = lear.admissible_features(frame, horizon=48)
    frame = frame.dropna(subset=features + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]).reset_index(drop=True)
    return frame, features, lear.TARGET


def choose_dates(dates, stage, max_days):
    if stage == "validation":
        chosen = dates[-(VALID_DAYS + RESERVED_FINAL_DAYS):-RESERVED_FINAL_DAYS]
    elif stage == "final":
        chosen = dates[-RESERVED_FINAL_DAYS:]
    else:
        raise ValueError("stage must be validation or final")
    return chosen[:max_days] if max_days else chosen


def run(stage, max_days):
    frame, features, target = load_data()
    dates = pd.DatetimeIndex(frame["settlementDate"].drop_duplicates())
    rows = []
    for number, day in enumerate(choose_dates(dates, stage, max_days), start=1):
        start = day - pd.Timedelta(days=CALIB_DAYS)
        train = frame.loc[(frame["settlementDate"] >= start) & (frame["settlementDate"] < day)].copy()
        test = frame.loc[frame["settlementDate"] == day].copy()
        threshold = float(train.loc[train[target] > 0, target].quantile(RISK_QUANTILE))
        train["spike"] = (train[target] >= threshold).astype(int)
        test["actual_spike"] = (test[target] >= threshold).astype(int)
        if len(train) < 10_000 or train["spike"].sum() == 0:
            raise ValueError(f"Insufficient spike examples before {day.date()}.")
        positive_weight = (len(train) - train["spike"].sum()) / train["spike"].sum()
        clf = model(float(positive_weight))
        clf.fit(train[features].to_numpy(dtype=float), train["spike"].to_numpy(dtype=int))
        test["risk_probability"] = clf.predict_proba(test[features].to_numpy(dtype=float))[:, 1]
        test["spike_threshold_gbp"] = threshold
        test["training_spike_rate"] = train["spike"].mean()
        rows.append(test[["settlementDate", "settlementPeriod", target, "actual_spike",
                          "risk_probability", "spike_threshold_gbp", "training_spike_rate"]])
        if number % 10 == 0:
            print(f"completed {number} days", flush=True)
    return pd.concat(rows, ignore_index=True)


def evaluate(predictions):
    y = predictions["actual_spike"].to_numpy(dtype=int)
    p = predictions["risk_probability"].to_numpy(dtype=float)
    precision, recall, thresholds = precision_recall_curve(y, p)
    alert = p >= 0.50
    tp, fp, fn = int(((alert == 1) & (y == 1)).sum()), int(((alert == 1) & (y == 0)).sum()), int(((alert == 0) & (y == 1)).sum())
    metrics = pd.DataFrame([{"n_periods": len(predictions), "n_spikes": int(y.sum()),
        "average_precision": average_precision_score(y, p), "brier_score": brier_score_loss(y, p),
        "alerts_at_50pct": int(alert.sum()), "precision_at_50pct": tp / (tp + fp) if tp + fp else 0.0,
        "recall_at_50pct": tp / (tp + fn) if tp + fn else 0.0,
        "prevalence_baseline_average_precision": float(y.mean()),
        "required_comparisons": "base rate, seasonal settlement-period rate, lagged spike persistence"}])
    return metrics, pd.DataFrame({"precision": precision[:-1], "recall": recall[:-1], "threshold": thresholds})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    parser.add_argument("--max-days", type=int)
    args = parser.parse_args()
    predictions = run(args.stage, args.max_days)
    metrics, curve = evaluate(predictions)
    suffix = f"{args.stage}_{'smoke' if args.max_days else 'full'}"
    predictions.to_csv(RESULTS / f"125_disebsp_spike_risk_{suffix}_predictions.csv", index=False)
    metrics.to_csv(RESULTS / f"125_disebsp_spike_risk_{suffix}_metrics.csv", index=False)
    curve.to_csv(RESULTS / f"125_disebsp_spike_risk_{suffix}_precision_recall.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
