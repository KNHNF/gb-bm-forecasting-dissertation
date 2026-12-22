import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("s213", ROOT / "src" / "213_build_f1x_extended_complete_flag.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def _inputs(n=60):
    dates = pd.date_range("2025-01-01", periods=n)
    f1 = pd.DataFrame({"date": dates, "neso_daily_cost_gbp": np.arange(n, dtype=float)})
    for c in mod.COMPONENTS + mod.OPTIONAL:
        f1[c] = 1.0
    cut = dates.tz_localize("Europe/London").tz_convert("UTC")
    wind = pd.DataFrame({"delivery_date": dates, "wind_da_earliest_mw": 5.0, "cutoff_utc": cut, "wind_fc_available_at_utc": cut - pd.Timedelta(hours=6)})
    return f1, wind

def test_lags_are_at_least_14_days():
    f1, wind = _inputs()
    df = mod.build(f1, wind)
    assert df.loc[20, "cost_lag14_gbp"] == 6.0 and df["cost_lag14_gbp"].iloc[:14].isna().all()
    assert "cost_lag1_gbp" not in df and "cost_lag7_gbp" not in df
    # lagged mean only uses days D-20..D-14
    assert df.loc[30, "cost_lag14_7d_mean_gbp"] == pytest.approx(np.mean(range(10, 17)))

def test_late_wind_forecast_rejected():
    f1, wind = _inputs()
    wind.loc[5, "wind_fc_available_at_utc"] = wind.loc[5, "cutoff_utc"]
    with pytest.raises(AssertionError):
        mod.build(f1, wind)
