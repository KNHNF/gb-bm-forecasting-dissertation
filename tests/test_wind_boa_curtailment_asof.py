import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("wb", ROOT / "src" / "201_fetch_wind_boa_curtailment.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw(dates):
    rows = []
    for d in dates:
        rows += [{"Date": d, "Settlement_Period": 1, "Generator_Name": "AAA-1", "Generator_Full_Name": "Alpha Wind Farm", "BOA_Volume": -10.0},
                 {"Date": d, "Settlement_Period": 2, "Generator_Name": "BBB-1", "Generator_Full_Name": "Bravo", "BOA_Volume": -5.0},
                 {"Date": d, "Settlement_Period": 3, "Generator_Name": "BBB-1", "Generator_Full_Name": "Bravo", "BOA_Volume": 2.0}]
    return pd.DataFrame(rows)


TEC = pd.DataFrame({"Project Name": ["Alpha", "Bravo Wind Farm"], "HOST TO": ["SHET", "NGET"]})


def _features(dates):
    raw = _raw(dates)
    mapping = mod.region_map(raw[["Generator_Name", "Generator_Full_Name"]], TEC)
    return mod.asof_features(mod.daily_curtailment(raw, mapping))


def test_lag14_and_scotland_split_bst():
    out = _features(pd.date_range("2025-07-01", "2025-07-10").strftime("%Y-%m-%d"))
    row = out.loc[out["delivery_date"] == "2025-07-15"].iloc[0]
    assert str(row["source_date"].date()) == "2025-07-01"
    assert row["lag14_wind_curtail_mwh"] == 15.0 and row["lag14_wind_curtail_scotland_mwh"] == 10.0
    assert row["lag14_wind_boa_net_mwh"] == -13.0
    assert row["cutoff_utc"] == pd.Timestamp("2025-07-14T23:00Z")
    mod.assert_asof(out)


def test_clock_change_and_gmt():
    out = _features(["2025-10-12", "2025-10-13"])
    row = out.loc[out["delivery_date"] == "2025-10-26"].iloc[0]   # clocks go back on 26 Oct
    assert row["cutoff_utc"] == pd.Timestamp("2025-10-25T23:00Z")
    assert row["source_available_at_utc"] < row["cutoff_utc"]
    row = out.loc[out["delivery_date"] == "2025-10-27"].iloc[0]
    assert row["cutoff_utc"] == pd.Timestamp("2025-10-27T00:00Z")
    mod.assert_asof(out)


def test_rejects_leaky_row():
    out = _features(["2025-01-01"])
    out.loc[0, "source_available_at_utc"] = out.loc[0, "cutoff_utc"]
    try:
        mod.assert_asof(out)
    except ValueError:
        return
    raise AssertionError("leak not detected")
