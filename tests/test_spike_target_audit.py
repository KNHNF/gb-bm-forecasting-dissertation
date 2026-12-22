"""Tests for strictly past-only spike labels."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "178_audit_spike_targets.py"
SPEC = importlib.util.spec_from_file_location("target_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_top_two_positive_never_flags_non_positive_values():
    values = pd.Series([9.0, 8.0, 0.0, -2.0])
    assert MODULE.top_two_positive(values).tolist() == [True, True, False, False]


def test_current_extreme_does_not_change_its_own_past_only_label():
    days = pd.date_range("2020-01-01", periods=732, freq="D")
    frame = pd.DataFrame({
        "settlementDate": days, "settlementPeriod": 1, "approx_cost_gbp": 1.0,
        "abs_niv_mwh": 1.0, "accepted_volume_mwh": 1.0,
    })
    frame.loc[730, "approx_cost_gbp"] = 100.0
    result = MODULE.rolling_labels(frame)
    assert bool(result.loc[730, "proxy_spike_p95"])
