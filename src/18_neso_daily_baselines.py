"""Define the chronological holdout and daily persistence baselines."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
PREDICTIONS = PROC / "neso_daily_baseline_holdout.parquet"
METRICS = RESULTS / "18_neso_daily_baseline_metrics.csv"
HOLDOUT_DAYS = 365


def evaluate(actual: np.ndarray, predicted: np.ndarray, model: str) -> dict:
    error = actual - predicted
    return {"model": model, "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error ** 2))}


def main() -> None:
    frame = pd.read_parquet(FEATURES)
    usable = frame.loc[frame["is_feature_complete"]].sort_values("date").copy()
    if len(usable) <= HOLDOUT_DAYS:
        raise ValueError("insufficient feature-complete rows for the fixed holdout")
    holdout = usable.iloc[-HOLDOUT_DAYS:].copy()
    holdout["baseline_lag1_gbp"] = holdout["cost_lag1_gbp"]
    holdout["baseline_lag7_gbp"] = holdout["cost_lag7_gbp"]
    y = holdout["neso_daily_cost_gbp"].to_numpy()
    metrics = pd.DataFrame([
        evaluate(y, holdout["baseline_lag1_gbp"].to_numpy(), "lag1_daily"),
        evaluate(y, holdout["baseline_lag7_gbp"].to_numpy(), "lag7_daily"),
    ])
    holdout.to_parquet(PREDICTIONS, index=False)
    metrics.to_csv(METRICS, index=False)
    print(f"Holdout: {holdout['date'].min().date()} to {holdout['date'].max().date()} ({len(holdout)} rows)")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))


if __name__ == "__main__":
    main()
