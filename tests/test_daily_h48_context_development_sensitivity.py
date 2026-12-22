import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "context_development", ROOT / "src" / "153_daily_h48_context_development_sensitivity.py"
)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_selection_ends_before_fixed_holdout(monkeypatch):
    monkeypatch.setattr(module, "HOLDOUT_DAYS", 3)
    monkeypatch.setattr(module, "CALIBRATION_DAYS", 2)
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    feature_columns = module.load_daily_model_module().FEATURE_COLUMNS
    base = pd.DataFrame({"date": dates, "is_feature_complete": True, "neso_daily_cost_gbp": 1.0})
    for column in feature_columns:
        base[column] = 1.0
    context = pd.DataFrame({"delivery_date": dates})
    for column in ["national_demand_mw", "margin_mw", "surplus_mw", "availability_total_mw"]:
        context[column] = 1.0

    selected = module.select_development_rows(base, context)

    assert selected["date"].max() < pd.Timestamp("2024-01-08")
    assert len(selected) == 7
