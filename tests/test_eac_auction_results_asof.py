import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("eac", ROOT / "src" / "196_fetch_eac_auction_results.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw():
    return pd.DataFrame({
        "auctionProduct": ["DCH", "DCH", "BR"],
        "serviceType": ["Response", "Response", "Balancing Reserve"],
        # EFA 1 of 2025-07-02 starts 23:00 BST = 22:00 UTC on 2025-07-01
        "deliveryStart": ["2025-07-01T22:00:00", "2025-07-02T22:00:00", "2025-07-02T02:00:00"],
        "deliveryEnd": ["2025-07-02T02:00:00", "2025-07-03T02:00:00", "2025-07-02T06:00:00"],
        "clearedVolume": [100, 200, 50], "clearingPrice": [5.0, 9.0, 3.0],
    })


def test_efa_day_mapping_and_d_plus_1_rule():
    frame = mod.clean(_raw())
    assert list(frame["efa_delivery_date"].dt.date.astype(str)) == ["2025-07-02", "2025-07-03", "2025-07-02"]
    # usable from the end of London day 2025-07-02 (23:59:59 BST = 22:59:59Z)
    assert frame["available_from_utc"].iloc[0] == pd.Timestamp("2025-07-02T22:59:59Z")


def test_target_uses_only_previous_efa_day():
    daily = mod.daily_by_delivery(mod.clean(_raw()))
    out = mod.asof_features(daily, ["2025-07-02", "2025-07-03", "2025-07-04"])
    by = out.set_index(out["delivery_date"].dt.date.astype(str))
    assert pd.isna(by.loc["2025-07-02", "eac_response_price_mean"])      # D itself not usable
    assert by.loc["2025-07-03", "eac_response_price_mean"] == 5.0          # D-1 results
    assert by.loc["2025-07-04", "eac_response_price_mean"] == 9.0
    mod.assert_asof(out)
    assert (out["cutoff_rule"] == "headline_london_D0").all()


def test_shift_one_second_earlier_never_admits_later_data():
    daily = mod.daily_by_delivery(mod.clean(_raw()))
    out = mod.asof_features(daily, ["2025-07-03"])
    assert (out["source_available_at_utc"] < out["cutoff_utc"]).all()
