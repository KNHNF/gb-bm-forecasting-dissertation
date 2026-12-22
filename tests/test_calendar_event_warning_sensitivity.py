"""Tests for development-only calendar-priority spike-warning sensitivity."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "139_calendar_event_warning_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("calendar_sensitivity", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_calendar_priority_uses_fixed_alert_budget_per_date():
    frame = pd.DataFrame({
        "settlementDate": pd.to_datetime(["2025-04-21"] * 3),
        "settlementPeriod": [1, 2, 3],
        "calendar_event": [False, True, False],
        "risk_probability": [0.9, 0.1, 0.8],
    })

    selected = MODULE.calendar_priority_alerts(frame)

    assert selected.tolist() == [True, True, False]
