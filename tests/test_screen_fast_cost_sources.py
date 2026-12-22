import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("s212", ROOT / "src" / "212_screen_fast_cost_sources_development.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def test_split_never_reaches_holdout():
    dates = pd.date_range("2020-01-01", periods=900)
    df = pd.DataFrame({"date": dates, "neso_daily_cost_gbp": 1.0, "is_feature_complete": True})
    dev, start = mod.split(df)
    assert dev["date"].max() < start and start == dates[-365]

def test_lag_by_date_handles_gaps():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-15", "2025-01-16"]), "x": [1.0, 2.0, 3.0]})
    lag = mod.lag_by_date(df, "x", 14)
    assert np.isnan(lag.iloc[0]) and lag.iloc[1] == 1.0 and np.isnan(lag.iloc[2])

def test_holm_and_dm():
    assert mod.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 2, 400), rng.normal(0, 1, 400)
    stat, p = mod.dm_test(a, b)
    assert stat > 0 and p < 0.01
