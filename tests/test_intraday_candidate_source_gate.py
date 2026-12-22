"""Tests for source-gate classifications."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "179_audit_intraday_candidate_sources.py"
SPEC = importlib.util.spec_from_file_location("candidate_gate", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_bid_offer_without_submission_timestamp_is_rejected():
    record = {"timeFrom": "2024-01-01T00:00:00Z", "timeTo": "2024-01-01T00:30:00Z", "bid": 1.0}
    assert MODULE.classify_candidate("bid_offer_data", [record])["gate_status"] == "reject"


def test_system_warning_without_delivery_interval_is_rejected():
    record = {"publishTime": "2024-01-01T00:00:00Z", "warningText": "example"}
    assert MODULE.classify_candidate("system_warnings", [record])["gate_status"] == "reject"
