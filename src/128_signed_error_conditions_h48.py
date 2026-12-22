"""Describe where the candidate h=48 wind forecast over- or under-predicts.

This diagnostic reads the frozen development predictions from script 127.
Positive signed error means the actual cost proxy exceeded the forecast
(under-prediction); negative signed error means over-prediction. It does not
fit, correct, select or evaluate a new predictive model.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
KEYS = ["settlementDate", "settlementPeriod"]


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def labelled_predictions(stage: str) -> pd.DataFrame:
    """Return baseline and wind errors with forecast-time contextual labels."""
    path = PROC / f"predictions_ex_ante_wind_demand_h48_{stage}_full.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path.name}. Run script 127 for the requested stage first."
        )
    predictions = pd.read_parquet(path)
    predictions = predictions[predictions["model"].isin(["baseline", "wind"])]
    pivot = predictions.pivot(
        index=KEYS + ["approx_cost_gbp"], columns="model", values="prediction"
    ).reset_index()
    if pivot[["baseline", "wind"]].isna().any().any():
        raise ValueError("Baseline and wind predictions must share every evaluation key.")

    sensitivity = load_module("127_ex_ante_wind_demand_h48_sensitivity.py", "sensitivity")
    lear = load_module("05_lear_baseline.py", "lear_baseline")
    contract = load_module("126_operator_support_contract.py", "contract")
    features = sensitivity.load_matched_data(lear, contract)
    labels = features[KEYS + ["wind_forecast_mean_mw", "hour", "day_of_week", "month", "season"]]
    output = pivot.merge(labels, on=KEYS, how="left", validate="one_to_one")
    if output["wind_forecast_mean_mw"].isna().any():
        raise ValueError("A prediction row has no matched wind forecast label.")
    output["signed_error_gbp"] = output["approx_cost_gbp"] - output["wind"]
    output["absolute_error_gbp"] = output["signed_error_gbp"].abs()
    output["baseline_signed_error_gbp"] = output["approx_cost_gbp"] - output["baseline"]
    output["wind_band"] = pd.qcut(
        output["wind_forecast_mean_mw"], q=5, duplicates="drop"
    ).astype(str)
    output["forecast_cost_band"] = pd.qcut(output["wind"], q=5, duplicates="drop").astype(str)
    output["hour_band"] = pd.cut(
        output["hour"], bins=[-1, 5, 11, 17, 23],
        labels=["00-05", "06-11", "12-17", "18-23"]
    ).astype(str)
    return output


def summarise(frame: pd.DataFrame, condition: str, value: str) -> pd.DataFrame:
    """Aggregate signed error by one explanatory condition."""
    grouped = frame.groupby(value, observed=True)
    result = grouped.agg(
        n=("signed_error_gbp", "size"),
        mean_actual_gbp=("approx_cost_gbp", "mean"),
        mean_forecast_gbp=("wind", "mean"),
        mean_signed_error_gbp=("signed_error_gbp", "mean"),
        median_signed_error_gbp=("signed_error_gbp", "median"),
        mean_absolute_error_gbp=("absolute_error_gbp", "mean"),
        underprediction_rate=("signed_error_gbp", lambda values: float((values > 0).mean())),
    ).reset_index().rename(columns={value: "condition_value"})
    result.insert(0, "condition", condition)
    return result


def build_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a fixed, interpretable condition table."""
    overall = pd.DataFrame({
        "condition": ["overall"],
        "condition_value": ["all validation settlement periods"],
        "n": [len(frame)],
        "mean_actual_gbp": [frame["approx_cost_gbp"].mean()],
        "mean_forecast_gbp": [frame["wind"].mean()],
        "mean_signed_error_gbp": [frame["signed_error_gbp"].mean()],
        "median_signed_error_gbp": [frame["signed_error_gbp"].median()],
        "mean_absolute_error_gbp": [frame["absolute_error_gbp"].mean()],
        "underprediction_rate": [(frame["signed_error_gbp"] > 0).mean()],
    })
    tables = [overall]
    for condition, column in [
        ("forecast_wind", "wind_band"),
        ("wind_model_forecast", "forecast_cost_band"),
        ("time_of_day", "hour_band"),
        ("day_of_week", "day_of_week"),
        ("month", "month"),
        ("season", "season"),
    ]:
        tables.append(summarise(frame, condition, column))
    return pd.concat(tables, ignore_index=True)


def write_summary(table: pd.DataFrame, stage: str) -> str:
    """Write a short factual reading guide without causal claims."""
    wind = table[table["condition"] == "forecast_wind"]
    highest_under = wind.loc[wind["mean_signed_error_gbp"].idxmax()]
    lowest_bias = wind.loc[wind["mean_signed_error_gbp"].idxmin()]
    if lowest_bias["mean_signed_error_gbp"] < 0:
        lowest_sentence = (
            f"The largest average over-prediction was {lowest_bias['condition_value']}: "
            f"GBP {lowest_bias['mean_signed_error_gbp']:,.0f} per settlement period "
            f"(n={int(lowest_bias['n']):,})."
        )
    else:
        lowest_sentence = (
            f"The smallest average signed error was {lowest_bias['condition_value']}: "
            f"GBP {lowest_bias['mean_signed_error_gbp']:,.0f} per settlement period "
            f"(n={int(lowest_bias['n']):,}), which was still under-prediction on average."
        )
    return (
        f"# Signed-error condition report, h=48 {stage}\n\n"
        "Positive signed error means the actual cost proxy was above the wind-model "
        "forecast. Negative signed error means the forecast was above the actual. "
        "These are descriptive development results, not causal explanations or a "
        "correction policy.\n\n"
        f"The largest average under-prediction across forecast-wind bands was "
        f"{highest_under['condition_value']}: GBP {highest_under['mean_signed_error_gbp']:,.0f} "
        f"per settlement period (n={int(highest_under['n']):,}). {lowest_sentence}\n"
    )


def main(stage: str) -> None:
    if stage != "validation":
        raise ValueError("This diagnostic is restricted to validation until final review.")
    frame = labelled_predictions(stage)
    table = build_report(frame)
    table.to_csv(RESULTS / f"128_signed_error_conditions_h48_{stage}.csv", index=False)
    summary = write_summary(table, stage)
    (RESULTS / f"128_signed_error_conditions_h48_{stage}_summary.md").write_text(
        summary, encoding="utf-8"
    )
    print(summary)
    print(table.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    arguments = parser.parse_args()
    main(arguments.stage)
