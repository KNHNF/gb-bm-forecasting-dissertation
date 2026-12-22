import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "172_build_remit_cutoff_features.py"
SPEC = importlib.util.spec_from_file_location("remit_features", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_active_overlap_uses_only_messages_known_at_cutoff():
    messages = pd.DataFrame({
        "mrid": ["a", "b", "c"],
        "revisionNumber": [1, 1, 1],
        "publishTime": ["2024-01-01T08:00:00Z", "2024-01-01T10:30:00Z", "2024-01-01T08:00:00Z"],
        "eventStartTime": ["2024-01-01T11:00:00Z"] * 3,
        "eventEndTime": ["2024-01-01T12:00:00Z"] * 3,
        "eventStatus": ["Active", "Active", "Dismissed"],
        "unavailableCapacity": [100.0, 200.0, 300.0],
        "fuelType": ["Gas", "Gas", "Wind"],
    })
    selected = MODULE.active_overlap(messages, pd.Timestamp("2024-01-01T09:00:00Z"), pd.Timestamp("2024-01-01T11:00:00Z"))
    assert selected["mrid"].tolist() == ["a"]


def test_active_overlap_keeps_only_latest_revision_for_same_mrid():
    messages = pd.DataFrame({
        "mrid": ["a", "a"], "revisionNumber": [1, 2],
        "publishTime": ["2024-01-01T08:00:00Z", "2024-01-01T08:30:00Z"],
        "eventStartTime": ["2024-01-01T11:00:00Z"] * 2,
        "eventEndTime": ["2024-01-01T12:00:00Z"] * 2,
        "eventStatus": ["Active", "Active"], "unavailableCapacity": [100.0, 150.0], "fuelType": ["Gas", "Gas"],
    })
    selected = MODULE.active_overlap(messages, pd.Timestamp("2024-01-01T09:00:00Z"), pd.Timestamp("2024-01-01T11:00:00Z"))
    assert selected["unavailableCapacity"].tolist() == [150.0]


def test_active_overlap_removes_an_earlier_active_revision_when_later_revision_is_dismissed():
    messages = pd.DataFrame({
        "mrid": ["a", "a"], "revisionNumber": [1, 2],
        "publishTime": ["2024-01-01T08:00:00Z", "2024-01-01T08:30:00Z"],
        "eventStartTime": ["2024-01-01T11:00:00Z"] * 2,
        "eventEndTime": ["2024-01-01T12:00:00Z"] * 2,
        "eventStatus": ["Active", "Dismissed"], "unavailableCapacity": [100.0, 0.0], "fuelType": ["Gas", "Gas"],
    })
    selected = MODULE.active_overlap(messages, pd.Timestamp("2024-01-01T09:00:00Z"), pd.Timestamp("2024-01-01T11:00:00Z"))
    assert selected.empty


def test_aggregate_caps_same_asset_at_normal_capacity():
    notices = pd.DataFrame({
        "assetId": ["plant", "plant"], "unavailableCapacity": [80.0, 70.0], "normalCapacity": [100.0, 100.0],
    })
    result = MODULE.aggregate_unavailability(notices)
    assert result["unavailable_mw_capped"] == 100.0
    assert result["same_asset_extra_notices"] == 1
