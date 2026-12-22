"""Tests for cut-off-safe REMIT interval aggregation."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "173_build_remit_2024_coverage.py"
SPEC = importlib.util.spec_from_file_location("remit_coverage", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def periods():
    return pd.DataFrame({
        "settlementDate": pd.to_datetime(["2024-01-01", "2024-01-01"]),
        "settlementPeriod": [1, 2],
        "period_start_utc": pd.to_datetime([
            "2024-01-01T11:00:00Z", "2024-01-01T11:30:00Z",
        ], utc=True),
    })


def messages():
    return pd.DataFrame({
        "mrid": ["kept", "cancelled", "cancelled"],
        "revisionNumber": [1, 1, 2],
        "publishTime": pd.to_datetime([
            "2024-01-01T08:00:00Z", "2024-01-01T08:00:00Z", "2024-01-01T08:30:00Z",
        ], utc=True),
        "eventStartTime": pd.to_datetime(["2024-01-01T11:00:00Z"] * 3, utc=True),
        "eventEndTime": pd.to_datetime(["2024-01-01T12:00:00Z"] * 3, utc=True),
        "eventStatus": ["Active", "Active", "Dismissed"],
        "unavailableCapacity": [100.0, 100.0, 0.0],
        "fuelType": ["Fossil Gas"] * 3,
        "assetId": ["asset-a", "asset-b", "asset-b"],
        "normalCapacity": [120.0, 120.0, 120.0],
    })


def test_later_dismissal_removes_prior_active_revision_at_the_cutoff():
    result = MODULE.summaries_at_cutoff(periods(), messages())
    assert result.active_notice_count.tolist() == [1, 1]
    assert result.unavailable_mw_capped.tolist() == [100.0, 100.0]


def test_asset_capacity_caps_distinct_overlapping_notice_threads():
    source = messages().iloc[[0]].copy()
    other = source.copy()
    other["mrid"] = "other"
    other["unavailableCapacity"] = 80.0
    other["assetId"] = "asset-a"
    result = MODULE.summaries_at_cutoff(periods(), pd.concat([source, other], ignore_index=True))
    assert result.active_notice_count.tolist() == [2, 2]
    assert result.unavailable_mw_capped.tolist() == [120.0, 120.0]
