import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "169_build_context_only_prospective_forecast.py"
SPEC = importlib.util.spec_from_file_location("context_only_forecast", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _history() -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=730, freq="D")
    frame = pd.DataFrame({"date": dates, "neso_daily_cost_gbp": range(1_000_000, 1_000_730)})
    for column in MODULE.CONTEXT_ONLY_COLUMNS:
        frame[column] = 1.0
    return frame


def _bundle() -> dict:
    return {
        "delivery_date": "2024-01-01",
        "wind_forecast_mean_mw": 2_100.0,
        "wind_forecast_peak_mw": 3_100.0,
        "wind_capacity_mean_mw": 4_000.0,
        "availability_total_mw": 35_000.0,
        "source_manifest_sha256": "a" * 64,
    }


def test_build_forecast_row_uses_bundle_for_all_live_context_values():
    row, train = MODULE.build_forecast_row(_history(), _bundle())
    assert len(train) == MODULE.CALIBRATION_ROWS
    assert row["date"].iloc[0] == pd.Timestamp("2024-01-01")
    assert row["wind_forecast_mean_mw"].iloc[0] == 2_100.0
    assert row["availability_total_mw"].iloc[0] == 35_000.0


def test_build_forecast_row_rejects_future_target_information():
    history = _history()
    later = history.iloc[[-1]].copy()
    later["date"] = pd.Timestamp("2024-01-01")
    with pytest.raises(ValueError, match="on or after delivery"):
        MODULE.build_forecast_row(pd.concat([history, later], ignore_index=True), _bundle())


def test_manifest_gate_accepts_complete_capture_at_delivery_start():
    manifest = {
        "delivery_date": "2024-01-01",
        "forecast_cutoff_utc": "2024-01-01T00:00:00+00:00",
        "captured_at_utc": "2024-01-01T00:05:00+00:00",
        "sources": [
            {"source": "neso_operational_wind", "eligible": True},
            {"source": "elexon_daily_demand", "eligible": True},
            {"source": "elexon_fou2t14d_availability", "eligible": True},
        ],
    }
    MODULE.validate_manifest_for_forecast(manifest)
