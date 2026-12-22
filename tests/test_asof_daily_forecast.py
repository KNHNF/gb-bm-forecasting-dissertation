import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "167_build_asof_daily_forecast.py"
SPEC = importlib.util.spec_from_file_location("asof_daily_forecast", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _history() -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=737, freq="D")
    frame = pd.DataFrame({"date": dates, "neso_daily_cost_gbp": range(1_000_000, 1_000_000 + len(dates))})
    frame["cost_lag1_gbp"] = frame["neso_daily_cost_gbp"].shift(1)
    frame["cost_lag7_gbp"] = frame["neso_daily_cost_gbp"].shift(7)
    frame["wind_forecast_mean_mw"] = 1_000.0
    frame["wind_forecast_peak_mw"] = 1_500.0
    frame["wind_capacity_mean_mw"] = 2_000.0
    frame["availability_total_mw"] = 30_000.0
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["month_sin"] = 0.0
    frame["month_cos"] = 1.0
    frame["is_feature_complete"] = frame[MODULE.FEATURE_COLUMNS].notna().all(axis=1)
    return frame


def _bundle() -> dict:
    return {
        "delivery_date": "2024-01-08",
        "wind_forecast_mean_mw": 2_100.0,
        "wind_forecast_peak_mw": 3_100.0,
        "wind_capacity_mean_mw": 4_000.0,
        "availability_total_mw": 35_000.0,
        "source_manifest_sha256": "a" * 64,
    }


def test_build_forecast_row_uses_only_history_before_delivery():
    history = _history()
    row, train = MODULE.build_forecast_row(history, _bundle())
    assert row["date"].iloc[0] == pd.Timestamp("2024-01-08")
    assert row["cost_lag1_gbp"].iloc[0] == history.loc[history["date"].eq("2024-01-07"), "neso_daily_cost_gbp"].iloc[0]
    assert len(train) == MODULE.CALIBRATION_ROWS
    assert train["date"].max() == pd.Timestamp("2024-01-07")


def test_build_forecast_row_rejects_missing_latest_lag():
    history = _history().loc[lambda frame: frame["date"].ne("2024-01-07")]
    with pytest.raises(ValueError, match="previous delivery day"):
        MODULE.build_forecast_row(history, _bundle())


def test_build_forecast_row_rejects_target_on_or_after_delivery():
    history = _history()
    future = history.iloc[[-1]].copy()
    future["date"] = pd.Timestamp("2024-01-08")
    with pytest.raises(ValueError, match="on or after delivery"):
        MODULE.build_forecast_row(pd.concat([history, future], ignore_index=True), _bundle())
