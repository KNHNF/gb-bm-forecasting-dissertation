import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "wind_intervals", ROOT / "src" / "131_wind_conformal_intervals_h48.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_interval_for_first_scored_date_does_not_use_future_error(monkeypatch):
    monkeypatch.setattr(module, "CALIBRATION_DAYS", 2)
    daily = pd.DataFrame({
        "settlementDate": pd.date_range("2026-01-01", periods=4, freq="D"),
        "actual": [10.0, 20.0, 30.0, 10_000.0],
        "forecast": [0.0, 0.0, 0.0, 0.0],
    })
    intervals = module.build_intervals(daily)
    assert intervals.iloc[0]["half_width_gbp"] == 20.0


def test_winkler_score_penalises_missed_interval(monkeypatch):
    monkeypatch.setattr(module, "CALIBRATION_DAYS", 2)
    daily = pd.DataFrame({
        "settlementDate": pd.date_range("2026-01-01", periods=3, freq="D"),
        "actual": [0.0, 0.0, 100.0], "forecast": [0.0, 0.0, 0.0],
    })
    intervals = module.build_intervals(daily)
    assert not intervals.iloc[0]["covered"]
    assert intervals.iloc[0]["winkler_score"] > intervals.iloc[0]["width_gbp"]


def test_finite_sample_quantile_is_not_below_maximum_for_two_scores():
    assert module.conformal_quantile(np.array([2.0, 7.0])) == 7.0
