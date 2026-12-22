"""Development-only comparison of calendar and calendar-plus-REMIT warnings.

The target is the rolling 95th percentile of positive DISEBSP proxy cost.
At each settlement period, features are limited to calendar fields and REMIT
state known no later than two hours before delivery. The newest 180 delivery
dates are reserved and are not run by default.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier


ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
KEYS = ["settlementDate", "settlementPeriod"]
CALIBRATION_DAYS = 730
VALIDATION_DAYS = 180
FINAL_HOLDOUT_DAYS = 180
RISK_QUANTILE = 0.95
ALERTS_PER_DAY = 2
REMIT_FEATURES = [
    "active_notice_count", "active_asset_count", "same_asset_extra_notices",
    "unavailable_mw_capped", "unavailable_mw_increase_30m",
    "unavailable_mw_decrease_30m", "active_notice_change_30m",
]
CALENDAR_FEATURES = ["settlementPeriod", "day_of_week", "month", "is_weekend"]


def split_dates(dates: pd.DatetimeIndex, stage: str) -> pd.DatetimeIndex:
    if len(dates) < CALIBRATION_DAYS + VALIDATION_DAYS + FINAL_HOLDOUT_DAYS:
        raise ValueError("Insufficient matched dates for the 730/180/180 split.")
    if stage == "validation":
        return dates[-(FINAL_HOLDOUT_DAYS + VALIDATION_DAYS):-FINAL_HOLDOUT_DAYS]
    if stage == "final":
        return dates[-FINAL_HOLDOUT_DAYS:]
    raise ValueError("stage must be validation or final")


def load_data() -> pd.DataFrame:
    base = pd.read_parquet(PROCESSED / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    remit = pd.read_parquet(PROCESSED / "remit_intraday_2021_2024_spike_features.parquet")
    remit["settlementDate"] = pd.to_datetime(remit["settlementDate"])
    frame = base.merge(remit, on=KEYS, how="inner", validate="one_to_one")
    required = ["approx_cost_gbp", *CALENDAR_FEATURES, *REMIT_FEATURES]
    frame = frame.dropna(subset=required).sort_values(KEYS).reset_index(drop=True)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate settlement-period keys after REMIT join.")
    return frame


def classifier(positive_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=2.0, scale_pos_weight=positive_weight,
        random_state=42, n_jobs=-1, objective="binary:logistic", eval_metric="logloss",
    )


def run(frame: pd.DataFrame, stage: str, max_days: int | None) -> pd.DataFrame:
    dates = pd.DatetimeIndex(frame.settlementDate.drop_duplicates()).sort_values()
    test_dates = split_dates(dates, stage)
    if max_days is not None:
        test_dates = test_dates[:max_days]
    outputs = []
    for count, day in enumerate(test_dates, start=1):
        train = frame.loc[(frame.settlementDate >= day - pd.Timedelta(days=CALIBRATION_DAYS)) & (frame.settlementDate < day)].copy()
        test = frame.loc[frame.settlementDate.eq(day)].copy()
        threshold = float(train.loc[train.approx_cost_gbp.gt(0), "approx_cost_gbp"].quantile(RISK_QUANTILE))
        train["actual_spike"] = train.approx_cost_gbp.ge(threshold).astype(int)
        test["actual_spike"] = test.approx_cost_gbp.ge(threshold).astype(int)
        positive_weight = (len(train) - train.actual_spike.sum()) / train.actual_spike.sum()
        seasonal = train.groupby("settlementPeriod").actual_spike.mean()
        test["seasonal_probability"] = test.settlementPeriod.map(seasonal).fillna(train.actual_spike.mean())
        for name, features in {
            "calendar_only": CALENDAR_FEATURES,
            "calendar_plus_remit": CALENDAR_FEATURES + REMIT_FEATURES,
        }.items():
            model = classifier(float(positive_weight))
            model.fit(train[features], train.actual_spike)
            test[name] = model.predict_proba(test[features])[:, 1]
        test["spike_threshold_gbp"] = threshold
        outputs.append(test[KEYS + ["approx_cost_gbp", "actual_spike", "spike_threshold_gbp", "seasonal_probability", "calendar_only", "calendar_plus_remit"]])
        if count % 25 == 0:
            print(f"completed {count}/{len(test_dates)} delivery dates", flush=True)
    return pd.concat(outputs, ignore_index=True)


def score(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ["seasonal_probability", "calendar_only", "calendar_plus_remit"]:
        ranked = predictions.copy()
        ranked["alert"] = ranked.groupby("settlementDate")[name].rank(method="first", ascending=False).le(ALERTS_PER_DAY)
        actual, alert = ranked.actual_spike.astype(bool), ranked.alert.astype(bool)
        tp = int((actual & alert).sum())
        fp = int((~actual & alert).sum())
        fn = int((actual & ~alert).sum())
        rows.append({
            "model": name, "n_periods": len(ranked), "n_spikes": int(actual.sum()),
            "average_precision": average_precision_score(actual, ranked[name]),
            "alerts": int(alert.sum()), "true_positives": tp, "false_positives": fp,
            "precision_at_two_alerts_per_day": tp / (tp + fp) if tp + fp else 0.0,
            "recall_at_two_alerts_per_day": tp / (tp + fn) if tp + fn else 0.0,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    parser.add_argument("--max-days", type=int)
    args = parser.parse_args()
    predictions = run(load_data(), args.stage, args.max_days)
    tag = f"{args.stage}_{'smoke' if args.max_days else 'full'}"
    predictions.to_parquet(PROCESSED / f"176_remit_spike_warning_{tag}_predictions.parquet", index=False)
    metrics = score(predictions)
    metrics.to_csv(RESULTS / f"176_remit_spike_warning_{tag}_metrics.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
