"""Development-only simulation of cautious corrections to the wind forecast.

The correction is decision support, not a replacement for the base forecast or
a recreation of dispatch. For each delivery date, it may use only residuals
observed before that date and forecast-time inputs known before delivery.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
WARMUP_DAYS = 30
BIAS_WINDOW_DAYS = 28
SHRINKAGE = 0.25
MIN_CAP_GBP = 20_000.0
MAX_FRACTION_OF_FORECAST = 0.25
FEATURE_COLUMNS = [
    "wind", "wind_forecast_mean_mw", "hour", "day_of_week", "month", "season",
]


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capped_adjustment(values: np.ndarray, base_forecast: np.ndarray) -> np.ndarray:
    """Keep proposed corrections within a fixed cautious operating bound."""
    cap = np.maximum(MIN_CAP_GBP, MAX_FRACTION_OF_FORECAST * np.abs(base_forecast))
    return np.clip(values, -cap, cap)


def simulate(frame: pd.DataFrame) -> pd.DataFrame:
    """Simulate corrections sequentially, never reading future actual costs."""
    required = ["settlementDate", "settlementPeriod", "approx_cost_gbp", "wind",
                "signed_error_gbp"] + FEATURE_COLUMNS[1:]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing correction inputs: {sorted(missing)}")
    work = frame.sort_values(["settlementDate", "settlementPeriod"]).copy()
    dates = pd.DatetimeIndex(work["settlementDate"].unique()).sort_values()
    if len(dates) <= WARMUP_DAYS:
        raise ValueError("Not enough development dates for the correction warm-up.")

    rows = []
    for index, day in enumerate(dates[WARMUP_DAYS:], start=WARMUP_DAYS):
        history_dates = dates[:index]
        bias_dates = history_dates[-BIAS_WINDOW_DAYS:]
        history = work[work["settlementDate"].isin(history_dates)]
        bias_history = work[work["settlementDate"].isin(bias_dates)]
        current = work[work["settlementDate"] == day].copy()
        base = current["wind"].to_numpy()

        period_bias = bias_history.groupby("settlementPeriod")["signed_error_gbp"].mean()
        global_bias = bias_history["signed_error_gbp"].mean()
        rolling = current["settlementPeriod"].map(period_bias).fillna(global_bias).to_numpy()

        learner = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        learner.fit(history[FEATURE_COLUMNS], history["signed_error_gbp"])
        learned = learner.predict(current[FEATURE_COLUMNS])

        current["no_adjustment"] = base
        current["fixed_upward_10pct"] = base + 0.10 * np.abs(base)
        current["rolling_period_bias"] = base + capped_adjustment(rolling, base)
        current["learned_shrunk_residual"] = base + capped_adjustment(
            SHRINKAGE * learned, base
        )
        rows.append(current)
    return pd.concat(rows, ignore_index=True)


def score(simulated: pd.DataFrame, lear) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score correction policies on identical post-warm-up observations."""
    models = [
        "no_adjustment", "fixed_upward_10pct", "rolling_period_bias",
        "learned_shrunk_residual",
    ]
    actual = simulated["approx_cost_gbp"].to_numpy()
    errors = {name: actual - simulated[name].to_numpy() for name in models}
    rows = []
    for name, error in errors.items():
        rows.append({"level": "per_SP", "model": name, "MAE": np.mean(np.abs(error)),
                     "RMSE": np.sqrt(np.mean(error ** 2)), "mean_signed_error_gbp": error.mean(),
                     "n": len(error)})
    daily = simulated.groupby("settlementDate").agg(
        actual=("approx_cost_gbp", "sum"), **{name: (name, "sum") for name in models}
    )
    daily_errors = {}
    for name in models:
        daily_errors[name] = daily["actual"].to_numpy() - daily[name].to_numpy()
        rows.append({"level": "per_day", "model": name,
                     "MAE": np.mean(np.abs(daily_errors[name])),
                     "RMSE": np.sqrt(np.mean(daily_errors[name] ** 2)),
                     "mean_signed_error_gbp": daily_errors[name].mean(), "n": len(daily)})
    comparisons = []
    for name in models[1:]:
        for level, base_error, candidate_error, horizon in [
            ("per_SP", errors["no_adjustment"], errors[name], 48),
            ("per_day", daily_errors["no_adjustment"], daily_errors[name], 1),
        ]:
            statistic, p_value, difference = lear.diebold_mariano(
                base_error, candidate_error, h=horizon
            )
            comparisons.append({
                "level": level, "comparison": f"no_adjustment_vs_{name}",
                "dm_statistic": statistic, "p_value": p_value,
                "mean_absolute_loss_difference": difference, "n": len(base_error),
                "newey_west_horizon": horizon,
            })
    return pd.DataFrame(rows), pd.DataFrame(comparisons)


def main(stage: str) -> None:
    if stage != "validation":
        raise ValueError("Correction selection is restricted to validation data.")
    conditions = load_module("128_signed_error_conditions_h48.py", "conditions")
    lear = load_module("05_lear_baseline.py", "lear_baseline")
    frame = conditions.labelled_predictions(stage)
    simulated = simulate(frame)
    metrics, dm = score(simulated, lear)
    simulated.to_parquet(PROC / "predictions_cautious_correction_h48_validation.parquet", index=False)
    metrics.to_csv(RESULTS / "129_cautious_correction_h48_validation_metrics.csv", index=False)
    dm.to_csv(RESULTS / "129_cautious_correction_h48_validation_dm.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
    print(dm.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    arguments = parser.parse_args()
    main(arguments.stage)
