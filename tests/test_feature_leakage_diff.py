"""Keep post-origin columns out of the frozen forecast feature contract."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_feature_leakage.py"
spec = importlib.util.spec_from_file_location("check_feature_leakage", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_current_contract_passes():
    assert all(status == "PASS" for _, _, status in module.check())


def test_realised_cost_column_fails():
    rows = module.check(table_columns={"neso_daily_cost_gbp", "realised_cost_after_origin"})
    assert ("realised_cost_after_origin", "no", "FAIL") in rows


def test_target_used_as_forecast_input_fails():
    rows = module.check(forecast_features={"neso_daily_cost_gbp"})
    assert ("neso_daily_cost_gbp", "yes", "FAIL") in rows
