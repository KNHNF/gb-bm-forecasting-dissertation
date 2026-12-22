"""Tests for target-free REMIT spike-study feature transforms."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "174_build_remit_spike_features.py"
SPEC = importlib.util.spec_from_file_location("remit_spike_features", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_mw_change_is_past_state_change_not_a_target_feature():
    source = pd.DataFrame({
        "settlementDate": pd.to_datetime(["2024-01-01"] * 3),
        "settlementPeriod": [1, 2, 3],
        "active_notice_count": [1, 2, 1],
        "active_asset_count": [1, 1, 1],
        "same_asset_extra_notices": [0, 1, 0],
        "unavailable_mw_capped": [100.0, 170.0, 120.0],
    })
    result = MODULE.add_predeclared_features(source)
    assert result.unavailable_mw_increase_30m.tolist() == [0.0, 70.0, 0.0]
    assert result.unavailable_mw_decrease_30m.tolist() == [0.0, 0.0, 50.0]
    assert result.active_notice_change_30m.tolist() == [0, 1, -1]
