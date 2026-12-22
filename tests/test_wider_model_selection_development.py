import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("selection", ROOT / "src" / "237_wider_model_selection_development.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_wider_pair_rejects_mismatched_actuals():
    rows = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01"],
        "group": ["wider", "wider"],
        "arm": ["ridge", "hist_gradient_boosting"],
        "actual_gbp": [10.0, 11.0],
        "prediction_gbp": [9.0, 9.0],
    })
    try:
        mod.wider_pair(rows)
        assert False
    except ValueError:
        pass


def test_compare_retains_both_when_hgb_is_not_better():
    pair = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=8),
        "actual_gbp": [10.0] * 8,
        "ridge_prediction_gbp": [9.0] * 8,
        "hgb_prediction_gbp": [8.0] * 8,
    })
    assert mod.compare(pair)["provisional_candidate"] == "retain_both"
