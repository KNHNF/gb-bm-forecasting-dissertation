"""Tests for REMIT warning data split and scoring rules."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "176_remit_spike_warning_comparison.py"
SPEC = importlib.util.spec_from_file_location("remit_warning", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_validation_and_final_splits_do_not_overlap():
    dates = pd.date_range("2022-01-01", periods=1_100, freq="D")
    validation = MODULE.split_dates(dates, "validation")
    final = MODULE.split_dates(dates, "final")
    assert len(validation) == 180
    assert len(final) == 180
    assert validation.max() < final.min()


def test_score_uses_fixed_two_alert_daily_workload():
    predictions = pd.DataFrame({
        "settlementDate": pd.to_datetime(["2024-01-01"] * 3),
        "actual_spike": [0, 1, 0],
        "seasonal_probability": [0.1, 0.9, 0.2],
        "calendar_only": [0.1, 0.8, 0.2],
        "calendar_plus_remit": [0.1, 0.7, 0.2],
    })
    scores = MODULE.score(predictions).set_index("model")
    assert scores.loc["calendar_plus_remit", "alerts"] == 2
    assert scores.loc["calendar_plus_remit", "true_positives"] == 1
