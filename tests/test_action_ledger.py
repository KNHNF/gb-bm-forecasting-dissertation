"""Tests for post-event action-ledger summaries."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "177_audit_historical_action_ledger.py"
SPEC = importlib.util.spec_from_file_location("action_ledger", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_ledger_summary_keeps_indicative_cashflow_separate_from_volume():
    depth = [{"indicatedImbalance": 10, "totalAcceptedOfferVolume": 20, "totalAcceptedBidVolume": -5}]
    acceptances = [{"bmUnit": "A"}, {"bmUnit": "A"}, {"bmUnit": "B"}]
    offers = [{"bmUnit": "A", "leadPartyName": "One", "totalCashflow": 12.5}]
    bids = [{"bmUnit": "B", "leadPartyName": "Two", "totalCashflow": -3.0}]
    result = MODULE.ledger_summary("2024-01-01", 1, depth, acceptances, offers, bids)
    assert result["accepted_bmu_count"] == 2
    assert result["indicative_cashflow_gbp"] == 9.5
    assert "not NESO total balancing cost" in result["interpretation_limit"]
