import importlib.util
from pathlib import Path

import pandas as pd

script = Path(__file__).resolve().parents[1] / "src" / "159_opmr_development_value_test.py"
spec = importlib.util.spec_from_file_location("opmr_value", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_prepare_development_rejects_rows_in_fixed_holdout():
    dates = pd.date_range("2020-01-01", periods=550, freq="D")
    base = pd.DataFrame({
        "date": dates,
        "is_feature_complete": True,
        "neso_daily_cost_gbp": 1.0,
    })
    daily = module.load_module("19_neso_daily_models.py", "daily_test")
    for column in daily.FEATURE_COLUMNS:
        base[column] = 1.0
    opmr = pd.DataFrame({"Date": dates})
    for column in module.OPMR_SOURCE_COLUMNS:
        opmr[column] = 1.0
    development, holdout_start = module.prepare_development(base, opmr)
    assert development["date"].max() < holdout_start
    assert len(development) == 185
