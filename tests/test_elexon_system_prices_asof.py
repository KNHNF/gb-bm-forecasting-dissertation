import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("sp", ROOT / "src" / "209_fetch_elexon_system_prices.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def _raw(day, n=48, created="2025-07-02T23:40:00Z"):
    start = pd.Timestamp(day).tz_localize("Europe/London").tz_convert("UTC")
    return pd.DataFrame({"settlementDate": day, "settlementPeriod": range(1, n + 1),
                         "startTime": [(start + pd.Timedelta(minutes=30 * i)).isoformat() for i in range(n)],
                         "createdDateTime": created, "systemSellPrice": 50.0, "systemBuyPrice": 50.0,
                         "netImbalanceVolume": [100.0 if i % 2 else -50.0 for i in range(n)],
                         "totalAcceptedOfferVolume": 10.0, "totalAcceptedBidVolume": -5.0})

def test_d3_and_quarantine_bst():
    raw = _raw("2025-07-01")
    raw.loc[3, "systemBuyPrice"] = 99999.0
    out = mod.asof_features(mod.daily(mod.clean(raw))).set_index("delivery_date")
    row = out.loc["2025-07-04"]
    assert row["d3_n_price_quarantined"] == 1 and row["d3_sbp_max"] == 50.0
    assert row["d3_niv_sum_mwh"] == 24 * 100 - 24 * 50
    assert row["cutoff_utc"] == pd.Timestamp("2025-07-03T23:00Z")
    assert not row["created_after_rule"]
    mod.assert_asof(out.reset_index())

def test_clock_change_short_day_and_late_revision():
    out = mod.asof_features(mod.daily(mod.clean(_raw("2025-03-30", 46, created="2025-06-01T00:00:00Z")))).set_index("delivery_date")
    assert out.loc["2025-04-02", "d3_n_sp"] == 46
    assert out.loc["2025-04-02", "created_after_rule"]
    assert out.loc["2025-04-02", "cutoff_utc"] == pd.Timestamp("2025-04-01T23:00Z")
