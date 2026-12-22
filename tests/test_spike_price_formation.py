import importlib.util
from pathlib import Path

import pandas as pd

MODULE = Path(__file__).parents[1] / "src" / "182_audit_spike_price_formation.py"
SPEC = importlib.util.spec_from_file_location("price_formation", MODULE)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(AUDIT)


def test_stack_metrics_counts_only_final_adjusted_volume():
    rows = [
        {"tlmAdjustedVolume": 10.0, "tlmAdjustedCost": 100.0, "finalPrice": 10.0, "soFlag": False},
        {"tlmAdjustedVolume": 0.0, "tlmAdjustedCost": 0.0, "finalPrice": 1000.0, "soFlag": True},
        {"tlmAdjustedVolume": 5.0, "tlmAdjustedCost": 50.0, "finalPrice": 10.0, "soFlag": True},
    ]
    result = AUDIT.stack_metrics(rows)
    assert result["stack_final_volume_mwh"] == 15.0
    assert result["stack_terminal_final_price_gbp_mwh"] == 10.0
    assert result["stack_calculated_price_gbp_mwh"] == 10.0
    assert result["stack_so_volume_share"] == 1 / 3


def test_classify_requires_stack_price_to_match_system_price():
    mismatch = pd.Series({
        "relevant_stack_calculated_price_gbp_mwh": 100.0,
        "system_price_gbp_mwh": 101.0,
        "relevant_stack_so_volume_share": 0.0,
        "relevant_stack_top_three_cost_share": 0.0,
    })
    assert AUDIT.classify(mismatch) == "stack_price_mismatch_review"


def test_audit_uses_offer_stack_when_system_is_short():
    case = pd.Series({
        "settlementDate": "2023-03-07", "settlementPeriod": 38,
        "netImbalanceVolume": 10.0, "systemBuyPrice": 100.0, "systemSellPrice": 20.0,
        "accepted_offer_volume_mwh": 10.0, "accepted_bid_volume_mwh": -2.0,
    })
    payload = {
        "offer_stack": [{"tlmAdjustedVolume": 10.0, "tlmAdjustedCost": 1000.0, "finalPrice": 100.0, "soFlag": False}],
        "bid_stack": [{"tlmAdjustedVolume": 5.0, "tlmAdjustedCost": -100.0, "finalPrice": 20.0, "soFlag": False}],
    }
    price = pd.Series({"systemBuyPrice": 100.0, "systemSellPrice": 20.0, "buyPriceAdjustment": 0.0, "sellPriceAdjustment": 0.0})
    result = AUDIT.audit_case(case, payload, price)
    assert result["system_direction"] == "short_offer_stack"
    assert result["price_formation_class"] == "concentrated_price_stack"


def test_adjustment_reconciles_a_stack_to_the_pre_adjustment_price():
    row = pd.Series({
        "relevant_stack_calculated_price_gbp_mwh": 151.0,
        "system_price_gbp_mwh": 156.85,
        "relevant_stack_so_volume_share": 0.0,
        "relevant_stack_top_three_cost_share": 1.0,
    })
    assert AUDIT.classify(row) == "stack_price_mismatch_review"
    row["system_price_gbp_mwh"] = 151.0
    assert AUDIT.classify(row) == "concentrated_price_stack"
