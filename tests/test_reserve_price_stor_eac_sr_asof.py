import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("rp", ROOT / "src" / "202_build_reserve_price_series.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

STOR = pd.DataFrame({"Service Delivery From": ["2026-03-30T04:00:00", "2026-03-30T04:00:00", "2026-03-31T04:00:00", "2026-03-31T04:00:00"],
                     "Market Clearing Price": [2.0, 4.0, 1.0, None], "Contracted MW": [10, 30, 20, 0],
                     "Status": ["Accepted", "Accepted", "Accepted", "Rejected"]})
EAC = pd.DataFrame({"serviceType": ["Slow Reserve", "Slow Reserve", "Slow Reserve", "Quick Reserve"],
                    "auctionProduct": ["PSR", "PSR", "NSR", "PQR"],
                    "deliveryStart": ["2026-03-31T22:00:00", "2026-04-01T10:00:00", "2026-03-31T22:00:00", "2026-03-31T22:00:00"],
                    "deliveryEnd": ["2026-04-01T02:00:00", "2026-04-01T14:00:00", "2026-04-01T02:00:00", "2026-04-01T02:00:00"],
                    "clearingPrice": [3.0, 5.0, 99.0, 99.0], "clearedVolume": [100, 100, 100, 100]})


def _features():
    return mod.asof_features(mod.combine(mod.stor_daily(STOR), mod.eac_sr_daily(EAC)))


def test_weighted_price_and_source_switch_bst():
    out = _features().set_index("delivery_date")
    assert out.loc["2026-03-31", "d1_reserve_price_gbp_mw_h"] == 3.5          # (2*10 + 4*30) / 40
    assert out.loc["2026-04-01", "d1_reserve_source"] == "STOR_DA"
    assert out.loc["2026-04-02", "d1_reserve_source"] == "EAC_PSR"           # EFA day 1 Apr (starts 23:00 BST 31 Mar)
    assert out.loc["2026-04-02", "d1_reserve_price_gbp_mw_h"] == 4.0          # NSR and PQR excluded
    assert out.loc["2026-04-02", "cutoff_utc"] == pd.Timestamp("2026-04-01T23:00Z")
    mod.assert_asof(out.reset_index())


def test_cutoff_just_after_spring_clock_change():
    out = _features().set_index("delivery_date")
    assert out.loc["2026-03-31", "cutoff_utc"] == pd.Timestamp("2026-03-30T23:00Z")  # BST already (clocks changed 29 Mar)
    assert out.loc["2026-03-31", "source_available_at_utc"] < out.loc["2026-03-31", "cutoff_utc"]
