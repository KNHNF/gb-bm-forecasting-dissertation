import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("cb", ROOT / "src" / "208_fetch_neso_constraint_breakdown.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def _raw(dates):
    return pd.DataFrame({"Date": dates, "Thermal constraints cost": 100.0, "Voltage constraints cost": 20.0,
                         "Increasing system inertia cost": 5.0, "Reducing largest loss cost": 0.0,
                         "Thermal constraints volume": -10.0, "Voltage constraints volume": 1.0,
                         "Increasing system inertia volume": 0.0, "Reducing largest loss volume": 0.0})

def test_lag14_and_total_bst():
    out = mod.asof_features(mod.clean(_raw(pd.date_range("2025-07-01", "2025-07-10").strftime("%Y-%m-%d")))).set_index("delivery_date")
    row = out.loc["2025-07-15"]
    assert str(row["source_date"].date()) == "2025-07-01"
    assert row["lag14_cost_constraint_total"] == 125.0 and row["lag14_cost_thermal"] == 100.0
    assert row["cutoff_utc"] == pd.Timestamp("2025-07-14T23:00Z")
    mod.assert_asof(out.reset_index())

def test_clock_change_gmt():
    out = mod.asof_features(mod.clean(_raw(["2025-10-12", "2025-10-13"]))).set_index("delivery_date")
    assert out.loc["2025-10-26", "cutoff_utc"] == pd.Timestamp("2025-10-25T23:00Z")
    assert out.loc["2025-10-27", "cutoff_utc"] == pd.Timestamp("2025-10-27T00:00Z")
    mod.assert_asof(out.reset_index())
