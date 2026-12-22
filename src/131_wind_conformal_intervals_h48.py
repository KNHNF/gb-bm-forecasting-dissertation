"""Development-only rolling conformal intervals for the wind h=48 forecast.

Daily intervals are formed around the existing daily aggregate wind forecast.
Each interval uses only absolute daily residuals from the preceding 60 observed
days. It does not refit or alter the point forecast.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
ALPHA = 0.10
CALIBRATION_DAYS = 60


def load_daily_forecasts(stage: str) -> pd.DataFrame:
    path = PROC / f"predictions_ex_ante_wind_demand_h48_{stage}_full.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}.")
    predictions = pd.read_parquet(path)
    wind = predictions[predictions["model"] == "wind"].copy()
    if wind.empty:
        raise ValueError("Wind forecast predictions are missing.")
    daily = wind.groupby("settlementDate").agg(
        actual=("approx_cost_gbp", "sum"), forecast=("prediction", "sum")
    ).reset_index().sort_values("settlementDate").reset_index(drop=True)
    if daily["settlementDate"].duplicated().any():
        raise ValueError("Daily interval input contains duplicate dates.")
    return daily


def conformal_quantile(scores: np.ndarray) -> float:
    """Finite-sample conformal quantile for two-sided coverage 1 - alpha."""
    if len(scores) == 0:
        raise ValueError("At least one residual is required for calibration.")
    level = min(np.ceil((len(scores) + 1) * (1 - ALPHA)) / len(scores), 1.0)
    return float(np.quantile(scores, level))


def build_intervals(daily: pd.DataFrame) -> pd.DataFrame:
    """Create intervals sequentially without reading same-day or future error."""
    work = daily.copy()
    work["absolute_error"] = (work["actual"] - work["forecast"]).abs()
    rows = []
    for index in range(CALIBRATION_DAYS, len(work)):
        history = work.iloc[index - CALIBRATION_DAYS:index]
        q = conformal_quantile(history["absolute_error"].to_numpy())
        current = work.iloc[index]
        rows.append({
            "settlementDate": current["settlementDate"], "actual": current["actual"],
            "forecast": current["forecast"], "half_width_gbp": q,
            "lower_gbp": current["forecast"] - q,
            "upper_gbp": current["forecast"] + q,
            "n_calibration_days": len(history),
        })
    output = pd.DataFrame(rows)
    output["covered"] = (output["actual"] >= output["lower_gbp"]) & (output["actual"] <= output["upper_gbp"])
    output["width_gbp"] = output["upper_gbp"] - output["lower_gbp"]
    below = output["actual"] < output["lower_gbp"]
    above = output["actual"] > output["upper_gbp"]
    output["winkler_score"] = output["width_gbp"].astype(float)
    output.loc[below, "winkler_score"] += (2 / ALPHA) * (output.loc[below, "lower_gbp"] - output.loc[below, "actual"])
    output.loc[above, "winkler_score"] += (2 / ALPHA) * (output.loc[above, "actual"] - output.loc[above, "upper_gbp"])
    return output


def metrics(intervals: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "nominal_coverage": 1 - ALPHA, "empirical_coverage": intervals["covered"].mean(),
        "mean_width_gbp": intervals["width_gbp"].mean(),
        "mean_winkler_score": intervals["winkler_score"].mean(),
        "n_dates": len(intervals), "calibration_days": CALIBRATION_DAYS,
    }])


def main(stage: str) -> None:
    if stage != "validation":
        raise ValueError("Interval design selection is restricted to validation data.")
    intervals = build_intervals(load_daily_forecasts(stage))
    summary = metrics(intervals)
    intervals.to_csv(RESULTS / "131_wind_conformal_intervals_h48_validation.csv", index=False)
    summary.to_csv(RESULTS / "131_wind_conformal_intervals_h48_validation_metrics.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    arguments = parser.parse_args()
    main(arguments.stage)
