import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "signed_error_conditions", ROOT / "src" / "128_signed_error_conditions_h48.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_condition_report_uses_actual_minus_forecast_sign():
    frame = pd.DataFrame({
        "approx_cost_gbp": [120.0, 80.0],
        "wind": [100.0, 100.0],
        "signed_error_gbp": [20.0, -20.0],
        "absolute_error_gbp": [20.0, 20.0],
        "wind_band": ["low", "high"],
        "forecast_cost_band": ["low", "high"],
        "hour_band": ["00-05", "18-23"],
        "day_of_week": [0, 1],
        "month": [1, 1],
        "season": [0, 0],
    })
    report = module.build_report(frame)
    overall = report[report["condition"] == "overall"].iloc[0]
    assert overall["mean_signed_error_gbp"] == 0.0
    assert overall["underprediction_rate"] == 0.5


def test_summary_does_not_describe_conditions_as_causal():
    table = pd.DataFrame({
        "condition": ["forecast_wind", "forecast_wind"],
        "condition_value": ["low", "high"],
        "n": [10, 10],
        "mean_signed_error_gbp": [5.0, -4.0],
    })
    summary = module.write_summary(table, "validation")
    assert "not causal explanations" in summary


def test_summary_does_not_call_positive_bias_overprediction():
    table = pd.DataFrame({
        "condition": ["forecast_wind", "forecast_wind"],
        "condition_value": ["low", "high"],
        "n": [10, 10],
        "mean_signed_error_gbp": [5.0, 4.0],
    })
    summary = module.write_summary(table, "validation")
    assert "still under-prediction" in summary
