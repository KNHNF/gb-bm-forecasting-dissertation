import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("bm", ROOT / "src" / "207_fetch_elexon_bm_cost.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw(dates, created_lag_h=37):
    return pd.DataFrame({"settlement_date": dates, "ebocf_offer_gbp": 10.0, "ebocf_bid_gbp": -2.0, "disbsad_cost_gbp": 1.0,
                         "ebocf_offer_sp": 48, "ebocf_bid_sp": 48,
                         "ebocf_max_created_utc": [(pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=created_lag_h)).isoformat() for d in dates]})


def test_d_minus_3_and_total_bst():
    out = mod.asof_features(mod.daily(_raw(list(pd.date_range("2025-07-01", "2025-07-08").strftime("%Y-%m-%d"))))).set_index("delivery_date")
    row = out.loc["2025-07-04"]
    assert str(row["source_date"].date()) == "2025-07-01"
    assert row["d3_elexon_bm_cost_gbp"] == 9.0
    assert row["cutoff_utc"] == pd.Timestamp("2025-07-03T23:00Z")
    assert not row["created_after_rule"]
    assert out.loc["2025-07-10", "d3_elexon_bm_cost_7d_sum"] == 63.0
    mod.assert_asof(out.reset_index())


def test_clock_change_and_late_revision_flag():
    out = mod.asof_features(mod.daily(_raw(["2025-10-23", "2025-10-24"], created_lag_h=24 * 30))).set_index("delivery_date")
    assert out.loc["2025-10-26", "cutoff_utc"] == pd.Timestamp("2025-10-25T23:00Z")
    assert out.loc["2025-10-27", "cutoff_utc"] == pd.Timestamp("2025-10-27T00:00Z")
    assert out.loc["2025-10-27", "created_after_rule"]
    mod.assert_asof(out.reset_index())


def test_reconcile(tmp_path):
    day = mod.daily(_raw(["2025-01-01", "2025-01-02", "2025-01-03"]))
    day["elexon_bm_cost_gbp"] = [9.0, 18.0, 27.0]
    path = tmp_path / "t.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]), "neso_daily_cost_gbp": [10.0, 20.0, 30.0]}).to_parquet(path)
    rec = mod.reconcile(day, path).set_index("period")
    assert abs(rec.loc["ALL", "ratio"] - 0.9) < 1e-9 and abs(rec.loc["ALL", "pearson"] - 1) < 1e-9


def test_placeholder_disbsad_excluded():
    assert mod.is_placeholder({"cost": 23999760.0, "volume": 240.0})
    assert not mod.is_placeholder({"cost": 4775.0, "volume": 25.0})
    assert not mod.is_placeholder({"cost": 10.0, "volume": 0.0})
