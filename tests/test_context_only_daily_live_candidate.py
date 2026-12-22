import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "168_context_only_daily_live_candidate.py"
SPEC = importlib.util.spec_from_file_location("context_only_candidate", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_select_development_data_keeps_only_predeclared_window():
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2023-12-31", "2024-01-01", "2024-12-31", "2025-01-01"]),
        "neso_daily_cost_gbp": [1, 2, 3, 4],
        "wind_forecast_mean_mw": [1.0] * 4,
        "wind_forecast_peak_mw": [1.0] * 4,
        "wind_capacity_mean_mw": [1.0] * 4,
        "availability_total_mw": [1.0] * 4,
        "day_of_week": [1] * 4,
        "month_sin": [0.0] * 4,
        "month_cos": [1.0] * 4,
    })
    selected = MODULE.select_development_data(frame)
    assert selected["date"].dt.date.astype(str).tolist() == ["2024-01-01", "2024-12-31"]


def test_context_only_columns_exclude_realised_cost_lags():
    assert "cost_lag1_gbp" not in MODULE.CONTEXT_ONLY_COLUMNS
    assert "cost_lag7_gbp" not in MODULE.CONTEXT_ONLY_COLUMNS
