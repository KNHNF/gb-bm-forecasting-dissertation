import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "operator_support_contract", ROOT / "src" / "126_operator_support_contract.py"
)
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


def test_validation_and_final_holdout_do_not_overlap():
    dates = pd.date_range("2020-01-01", periods=1_100, freq="D")
    validation = contract.split_dates(dates, "validation")
    final = contract.split_dates(dates, "final")
    assert len(validation) == 180
    assert len(final) == 180
    assert validation.max() < final.min()


def test_ex_ante_rejects_forecast_at_delivery_start():
    frame = pd.DataFrame({
        "date": ["2026-01-02"],
        "issued": ["2026-01-02T00:00:00Z"],
    })
    with pytest.raises(ValueError, match="at or after delivery start"):
        contract.assert_ex_ante(frame, "date", "issued", "test source")


def test_duplicate_keys_are_rejected():
    frame = pd.DataFrame({"date": ["2026-01-01", "2026-01-01"], "sp": [1, 1]})
    with pytest.raises(ValueError, match="duplicate"):
        contract.assert_unique_keys(frame, ["date", "sp"], "test source")
