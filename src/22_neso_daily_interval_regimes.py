"""Describe NESO interval coverage by realised and forecast-available regimes."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
INTERVALS = PROC / "neso_daily_interval_holdout.parquet"
OUT = RESULTS / "22_neso_daily_interval_regimes.csv"


def coverage_rows(frame: pd.DataFrame, model: str, confidence: int, group: str) -> list[dict]:
    lower = frame[f"{model}_lower_{confidence}"]
    upper = frame[f"{model}_upper_{confidence}"]
    covered = frame["actual_neso_daily_cost_gbp"].between(lower, upper)
    rows = []
    for label, subset in frame.assign(_covered=covered).groupby(group, observed=True):
        rows.append({
            "model": f"{model}_daily",
            "confidence": confidence / 100,
            "regime_type": group,
            "regime": str(label),
            "n_days": len(subset),
            "coverage": subset["_covered"].mean(),
            "mean_interval_width_gbp": (upper.loc[subset.index] - lower.loc[subset.index]).mean(),
        })
    return rows


def prepare(intervals: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    columns = ["date", "wind_forecast_mean_mw", "availability_total_mw"]
    frame = intervals.merge(features[columns], on="date", how="left", validate="one_to_one")
    if frame[["wind_forecast_mean_mw", "availability_total_mw"]].isna().any().any():
        raise ValueError("missing forecast-available regime fields")
    frame["actual_cost_regime"] = np.where(
        frame["actual_neso_daily_cost_gbp"] >= frame["actual_neso_daily_cost_gbp"].quantile(0.90),
        "top_decile", "below_top_decile"
    )
    frame["wind_forecast_tercile"] = pd.qcut(frame["wind_forecast_mean_mw"], 3, labels=["low", "mid", "high"])
    frame["availability_tercile"] = pd.qcut(frame["availability_total_mw"], 3, labels=["low", "mid", "high"])
    frame["month"] = pd.to_datetime(frame["date"]).dt.month.astype(str)
    return frame


def main() -> None:
    frame = prepare(pd.read_parquet(INTERVALS), pd.read_parquet(FEATURES))
    rows = []
    for model in ("ridge", "xgb"):
        for confidence in (80, 90):
            for group in ("actual_cost_regime", "wind_forecast_tercile", "availability_tercile", "month"):
                rows.extend(coverage_rows(frame, model, confidence, group))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()