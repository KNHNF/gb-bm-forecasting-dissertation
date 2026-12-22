"""Tests for deterministic calendar events in the spike event registry."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "138_build_event_registry.py"
SPEC = importlib.util.spec_from_file_location("event_registry", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_calendar_events_include_england_easter_monday_and_dst():
    events = MODULE.calendar_events(pd.Series(pd.to_datetime(["2025-03-30", "2025-04-21"])))

    assert set(events["event_type"]) == {"bank_holiday", "dst_transition"}
    assert events.loc[events["event_type"] == "bank_holiday", "event_name"].iloc[0] == "Easter Monday"
    assert events["known_before_delivery"].all()


def test_expansion_preserves_only_available_settlement_periods():
    events = pd.DataFrame([{
        "event_id": "bank_holiday_2025-04-21",
        "event_type": "bank_holiday",
        "event_name": "Easter Monday",
        "start_date": pd.Timestamp("2025-04-21"),
        "end_date": pd.Timestamp("2025-04-22"),
        "known_before_delivery": True,
        "source": "test",
    }])
    features = pd.DataFrame({
        "settlementDate": pd.to_datetime(["2025-04-20", "2025-04-21", "2025-04-21"]),
        "settlementPeriod": [48, 1, 2],
    })

    expanded = MODULE.expand_to_settlement_periods(events, features)

    assert expanded[["settlementDate", "settlementPeriod"]].values.tolist() == [
        [pd.Timestamp("2025-04-21"), 1],
        [pd.Timestamp("2025-04-21"), 2],
    ]
    assert expanded["event_id"].eq("bank_holiday_2025-04-21").all()
