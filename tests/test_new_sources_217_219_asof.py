import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
def load(f):
    s = importlib.util.spec_from_file_location(f[:3], ROOT / "src" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m217 = load("217_fetch_elexon_solar_wind_forecast.py"); m218 = load("218_fetch_elexon_demand_forecast.py"); m219 = load("219_build_interconnector_flows.py")

def test_217_uses_only_pre_cutoff_issue_and_quarantines():
    rows = []
    for sp in range(1, 49):
        for psr, q in [("Solar", 100.0), ("Wind Onshore", 1000.0), ("Wind Offshore", 3000.0)]:
            rows.append({"settlementDate": "2024-07-01", "settlementPeriod": sp, "psrType": psr, "quantity": q, "publishTime": "2024-06-30T16:45:00Z"})
            rows.append({"settlementDate": "2024-07-01", "settlementPeriod": sp, "psrType": psr, "quantity": 9e3, "publishTime": "2024-06-30T23:30:00Z"})  # after BST cut-off 23:00Z
    raw = pd.DataFrame(rows); raw.loc[0, "quantity"] = -5.0
    f = m217.features(raw)
    assert f.loc[0, "da_wind_dgws_mean_mw"] == 4000.0 and f.loc[0, "n_quarantined"] == 1
    assert (f["source_available_at_utc"] < f["cutoff_utc"]).all()

def test_218_latest_issue_before_cutoff_only():
    rows = [{"target_date": "2024-01-10", "settlementDate": "2024-01-10", "settlementPeriod": sp, "demand": d, "publishTime": p}
            for sp in range(1, 49) for d, p in [(30000, "2024-01-09T23:15:00Z"), (99999, "2024-01-10T00:15:00Z"), (20000, "2024-01-09T22:45:00Z")]]
    f = m218.features(pd.DataFrame(rows))
    assert f.loc[0, "ndf_mean_mw"] == 30000 and f.loc[0, "ndf_n_sp"] == 48

def test_219_d1_periods_after_cutoff_dropped():
    rows = [{"_kind": "fuel", "fuelType": "INTFR", "settlementDate": "2024-01-09", "settlementPeriod": sp, "generation": -500.0 if sp <= 10 else 1000.0,
             "publishTime": (pd.Timestamp("2024-01-09T00:30Z") + pd.Timedelta(minutes=30 * sp)).isoformat()} for sp in range(1, 49)]
    f = m219.features(pd.DataFrame(rows))
    assert f.loc[0, "d1_ic_n_sp"] == 46 and np.isclose(f.loc[0, "d1_ic_export_sp_share"], 10 / 46)
