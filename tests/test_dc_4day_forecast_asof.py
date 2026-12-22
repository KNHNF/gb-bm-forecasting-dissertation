import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("dc", ROOT / "src" / "197_fetch_dc_4day_forecast.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw():
    efa = {f"EFA_{i}": [10 * i, 20 * i, 30 * i] for i in range(1, 7)}
    return pd.DataFrame({"Forecast_Created": ["2025-07-01", "2025-07-02", "2025-07-03"],
                         "Forecast_Target_Date": ["2025-07-03"] * 3, "Service_Type": ["DC-L"] * 3, **efa})


def test_latest_admissible_forecast_is_d_minus_1():
    out = mod.asof_features(mod.clean(_raw()))
    row = out.iloc[0]
    assert str(row["source_created"].date()) == "2025-07-02"   # created on D excluded
    assert row["dc_dcl_efa_max"] == 120
    assert row["cutoff_utc"] == pd.Timestamp("2025-07-02T23:00Z")  # BST London midnight
    mod.assert_asof(out)


def test_gmt_day_cutoff():
    raw = _raw().assign(Forecast_Created=["2025-01-13", "2025-01-14", "2025-01-15"], Forecast_Target_Date=["2025-01-15"] * 3)
    out = mod.asof_features(mod.clean(raw))
    assert out.iloc[0]["cutoff_utc"] == pd.Timestamp("2025-01-15T00:00Z")
    assert str(out.iloc[0]["source_created"].date()) == "2025-01-14"
