"""Report eligible daily-model windows without treating missing history as evidence.

The fixed daily model needs 730 earlier feature-complete observations. Its
full feature stack begins on 3 April 2021, so pre-COVID, COVID and the 2022
energy-crisis period cannot be scored under the unchanged specification.
Development predictions are generated only before the frozen final holdout.
The holdout metrics are read from the already saved frozen predictions.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
HOLDOUT = PROC / "neso_daily_model_holdout.parquet"
CALIBRATION_ROWS = 730
DEVELOPMENT_WINDOWS = {
    "Later 2023": ("2023-01-01", "2023-12-31"),
    "Later 2024": ("2024-01-01", "2024-12-31"),
}
UNAVAILABLE_WINDOWS = {
    "Pre-COVID\n(2019)": "no feature stack",
    "COVID\n(2020)": "no feature stack",
    "Recovery\n(2021)": "insufficient calibration",
    "Energy crisis\n(2022)": "insufficient calibration",
}
FEATURE_STACK_START = pd.Timestamp("2021-04-03")


def load_daily_module():
    spec = importlib.util.spec_from_file_location("daily_models", ROOT / "src" / "19_neso_daily_models.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def prepare_development(frame: pd.DataFrame, holdout_start: pd.Timestamp) -> pd.DataFrame:
    """Return complete rows strictly before the protected final holdout."""
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.loc[data["is_feature_complete"] & (data["date"] < holdout_start)]
    return data.sort_values("date").reset_index(drop=True)


def predict_development(frame: pd.DataFrame) -> pd.DataFrame:
    """Rolling-refit predictions with the unchanged script-19 XGBoost specification."""
    daily = load_daily_module()
    rows = []
    for position in range(CALIBRATION_ROWS, len(frame)):
        train = frame.iloc[position - CALIBRATION_ROWS:position]
        test = frame.iloc[position]
        model = XGBRegressor(**daily.XGB_PARAMS)
        model.fit(
            train[daily.FEATURE_COLUMNS].to_numpy(dtype=float),
            train["neso_daily_cost_gbp"].to_numpy(dtype=float),
        )
        prediction = model.predict(test[daily.FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1))[0]
        rows.append({
            "date": test["date"],
            "actual_neso_daily_cost_gbp": test["neso_daily_cost_gbp"],
            "baseline_lag1_gbp": test["cost_lag1_gbp"],
            "pred_xgb": prediction,
        })
    return pd.DataFrame(rows)


def score_window(predictions: pd.DataFrame, label: str, start: str, end: str, source: str) -> dict:
    daily = load_daily_module()
    subset = predictions.loc[predictions["date"].between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    if subset.empty:
        raise ValueError(f"no eligible predictions for {label}")
    actual = subset["actual_neso_daily_cost_gbp"].to_numpy(dtype=float)
    lag1 = subset["baseline_lag1_gbp"].to_numpy(dtype=float)
    xgb = subset["pred_xgb"].to_numpy(dtype=float)
    lag1_metrics = daily.evaluate(actual, lag1, "lag1")
    xgb_metrics = daily.evaluate(actual, xgb, "xgb")
    return {
        "window": label,
        "source": source,
        "start_date": subset["date"].min().date().isoformat(),
        "end_date": subset["date"].max().date().isoformat(),
        "n_days": len(subset),
        "lag1_mae_gbp": lag1_metrics["MAE"],
        "xgb_mae_gbp": xgb_metrics["MAE"],
        "lag1_rmse_gbp": lag1_metrics["RMSE"],
        "xgb_rmse_gbp": xgb_metrics["RMSE"],
        "xgb_mae_reduction_pct": 100 * (1 - xgb_metrics["MAE"] / lag1_metrics["MAE"]),
    }


def make_figure(metrics: pd.DataFrame, development_predictions: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    figure, (timeline, axis) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    timeline_start = pd.Timestamp("2019-01-01")
    timeline_end = pd.Timestamp("2026-06-01")
    holdout_row = metrics.loc[metrics["source"].eq("frozen holdout")].iloc[0]
    first_prediction = development_predictions["date"].min()
    holdout_start = pd.Timestamp(holdout_row["start_date"])
    holdout_end = pd.Timestamp(holdout_row["end_date"])
    to_number = mdates.date2num
    timeline.broken_barh([(to_number(timeline_start), to_number(FEATURE_STACK_START) - to_number(timeline_start))],
                         (15, 5), facecolors="#d9d9d9")
    timeline.broken_barh([(to_number(FEATURE_STACK_START), to_number(holdout_end) - to_number(FEATURE_STACK_START))],
                         (15, 5), facecolors="#ccece6")
    timeline.broken_barh([(to_number(FEATURE_STACK_START), to_number(first_prediction) - to_number(FEATURE_STACK_START))],
                         (5, 5), facecolors="#eeeeee")
    timeline.broken_barh([(to_number(first_prediction), to_number(holdout_start) - to_number(first_prediction))],
                         (5, 5), facecolors="#1b9e77")
    timeline.broken_barh([(to_number(holdout_start), to_number(holdout_end) - to_number(holdout_start))],
                         (5, 5), facecolors="#5b6b7a")
    timeline.text(pd.Timestamp("2020-02-01"), 17.5, "Not available", ha="center", va="center", color="#444444", fontsize=8)
    timeline.text(pd.Timestamp("2022-05-01"), 7.5, "730-day warm-up", ha="center", va="center", color="#555555", fontsize=8)
    timeline.text(pd.Timestamp("2024-02-01"), 7.5, "Development\n430 scored days", ha="center", va="center", color="white", fontsize=8)
    timeline.text(pd.Timestamp("2025-09-01"), 7.5, "Protected holdout\n365 days", ha="center", va="center", color="white", fontsize=8)
    timeline.set_ylim(0, 25)
    timeline.set_yticks([7.5, 17.5], ["Model scoring", "Feature stack"])
    timeline.set_xlim(timeline_start, timeline_end)
    timeline.set_title("What the frozen model can cover")
    timeline.grid(axis="x", color="#e5e5e5", linewidth=0.7)
    timeline.set_axisbelow(True)

    selected = metrics.reset_index(drop=True)
    labels = [f"{row.window}\n(n={row.n_days})" for row in selected.itertuples()]
    positions = np.arange(len(selected))
    width = 0.34
    axis.bar(positions - width / 2, selected["lag1_mae_gbp"] / 1e6,
             width=width, color="#5b6b7a", label="Lag-1 persistence")
    bars = axis.bar(positions + width / 2, selected["xgb_mae_gbp"] / 1e6,
                    width=width, color="#1b9e77", label="XGBoost")
    for position, bar, reduction in zip(positions, bars, selected["xgb_mae_reduction_pct"]):
        axis.text(position + width / 2, bar.get_height() + 0.08, f"{reduction:.1f}% lower", ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, max(1.2, (metrics[["lag1_mae_gbp", "xgb_mae_gbp"]].to_numpy().max() / 1e6) * 1.22))
    axis.set_ylabel("MAE (GBP millions per day)")
    axis.set_title("Accuracy in scored windows only")
    axis.legend(loc="upper left", frameon=False)
    figure.suptitle("Daily h=48 forecast: coverage and accuracy", y=0.98, fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output)


def main() -> None:
    holdout = pd.read_parquet(HOLDOUT)
    holdout["date"] = pd.to_datetime(holdout["date"])
    holdout_start = holdout["date"].min()
    development = prepare_development(pd.read_parquet(FEATURES), holdout_start)
    development_predictions = predict_development(development)
    if development_predictions["date"].max() >= holdout_start:
        raise ValueError("development prediction overlaps frozen final holdout")
    rows = [score_window(development_predictions, label, start, end, "development")
            for label, (start, end) in DEVELOPMENT_WINDOWS.items()]
    rows.append(score_window(holdout, "Protected holdout", str(holdout["date"].min().date()),
                             str(holdout["date"].max().date()), "frozen holdout"))
    metrics = pd.DataFrame(rows)
    development_predictions.to_parquet(PROC / "164_daily_model_development_predictions.parquet", index=False)
    metrics.to_csv(RESULTS / "164_daily_model_regime_metrics.csv", index=False)
    make_figure(metrics, development_predictions, RESULTS / "164_daily_model_regime_coverage.png")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))


if __name__ == "__main__":
    main()
