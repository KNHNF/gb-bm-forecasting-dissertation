import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("fw", ROOT / "src" / "210_fetch_elexon_fuel_and_wind.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def _fuel(day, wind=1000.0, n=48):
    rows = []
    for sp in range(1, n + 1):
        for fuel, gen in [("WIND", wind), ("CCGT", 5000.0), ("NUCLEAR", 6000.0)]:
            rows.append({"_kind": "fuel", "settlementDate": day, "settlementPeriod": sp, "fuelType": fuel,
                         "generation": gen,
                         "publishTime": (pd.Timestamp(day).tz_localize("Europe/London") + pd.Timedelta(minutes=30 * sp + 30)).tz_convert("UTC").isoformat()})
    rows[0]["generation"] = 999999.0  # quarantined
    return pd.DataFrame(rows)

def _wind(day, publish="2025-07-01T03:30:00Z", gen=1100.0):
    return pd.DataFrame({"_kind": ["wind_earliest", "wind_latest"], "settlementDate": day, "settlementPeriod": [1, 1],
                         "generation": [gen, gen + 50], "publishTime": [publish, f"{day}T23:30:00Z"]})

def test_d1_outturn_and_da_forecast_bst():
    raw = pd.concat([_fuel("2025-07-01"), _fuel("2025-07-02"), _wind("2025-07-02"), _wind("2025-07-01", publish="2025-06-29T03:30:00Z", gen=1300.0)])
    out = mod.asof_features(mod.daily_fuel(mod.clean_fuel(raw)), mod.daily_wind_fc(mod.clean_wind(raw))).set_index("delivery_date")
    row = out.loc["2025-07-02"]
    assert abs(row["d1_fuel_mw_WIND"] - 1000) < 1e-6
    assert row["d1_n_gen_quarantined"] == 1 and row["d1_n_sp"] == 46   # SP47/48 published after the cut-off
    assert abs(row["wind_da_error_d1_mw"] - 300) < 1e-6   # forecast for 1 Jul (1300) minus 1 Jul outturn (1000)
    assert row["wind_da_earliest_mw"] == 1100
    assert row["cutoff_utc"] == pd.Timestamp("2025-07-01T23:00Z")
    mod.assert_asof(out.reset_index())

def test_late_forecast_scrubbed_and_gmt_cutoff():
    raw = pd.concat([_fuel("2025-01-14"), _wind("2025-01-15", publish="2025-01-15T01:00:00Z")])
    out = mod.asof_features(mod.daily_fuel(mod.clean_fuel(raw)), mod.daily_wind_fc(mod.clean_wind(raw))).set_index("delivery_date")
    assert pd.isna(out.loc["2025-01-15", "wind_da_earliest_mw"])  # published after cut-off
    assert out.loc["2025-01-15", "cutoff_utc"] == pd.Timestamp("2025-01-15T00:00Z")
    assert out.loc["2025-01-15", "d1_fuel_mw_WIND"] == 1000


def test_interconnector_and_pumping_negatives_kept():
    raw = pd.DataFrame({"_kind": "fuel", "settlementDate": "2025-07-01", "settlementPeriod": [1, 1, 1, 1],
                        "fuelType": ["INTFR", "PS", "CCGT", "WIND"], "generation": [-1500.0, -2000.0, -500.0, 60000.0],
                        "publishTime": "2025-07-01T00:30:00Z"})
    clean = mod.clean_fuel(raw).set_index("fuelType")
    assert not clean.loc["INTFR", "gen_quarantined"] and clean.loc["INTFR", "generation"] == -1500
    assert not clean.loc["PS", "gen_quarantined"] and clean.loc["PS", "generation"] == -2000
    assert clean.loc["CCGT", "gen_quarantined"] and clean.loc["WIND", "gen_quarantined"]
