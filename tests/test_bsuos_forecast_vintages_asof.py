import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("bs", ROOT / "src" / "204_fetch_bsuos_forecast_vintages.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _vintage(name, created, months, totals, new_schema=False):
    col = "Balancing Costs (Central) £m" if new_schema else "Total (£m)"
    return pd.DataFrame({"Month": months, col: totals, "vintage_name": name,
                         "vintage_created_utc": created, "vintage_modified_utc": created})


RAW = pd.concat([
    _vintage("Dec_20", "2021-01-07T12:00:00", ["Dec-20", "Jan-21"], [100.0, 310.0]),
    _vintage("January 2021", "2021-01-15T10:00:00", ["Jan-21", "Feb-21"], [372.0, 280.0]),
    _vintage("July 2025", "2025-06-30T22:30:00", ["01/07/2025", "01/08/2025"], [310.0, 340.0], new_schema=True),
])


def test_backfill_rule_and_latest_vintage():
    out = mod.asof_features(mod.clean(RAW), ["2021-01-07", "2021-01-08", "2021-01-15", "2021-01-16"]).set_index("delivery_date")
    assert "2021-01-07" not in out.index.strftime("%Y-%m-%d")          # backfill upload is on 7 Jan itself
    assert out.loc["2021-01-08", "vintage_name"] == "Dec_20" and bool(out.loc["2021-01-08", "backfill_vintage"])
    assert out.loc["2021-01-08", "bsuos_fc_daily_cost_gbpm"] == 10.0     # 310 / 31
    assert out.loc["2021-01-15", "vintage_name"] == "Dec_20"             # Jan vintage uploaded on D itself
    assert out.loc["2021-01-16", "vintage_name"] == "January 2021"
    assert out.loc["2021-01-16", "cutoff_utc"] == pd.Timestamp("2021-01-16T00:00Z")
    mod.assert_asof(out.reset_index())


def test_bst_upload_late_evening_utc():
    out = mod.asof_features(mod.clean(RAW), ["2025-07-01", "2025-07-02"]).set_index("delivery_date")
    # uploaded 22:30 UTC (23:30 BST) on 30 Jun: before the 1 Jul cut-off at 23:00 UTC, so usable for 1 Jul
    assert out.loc["2025-07-01", "total_basis"] == "Balancing Costs (Central) £m"
    assert out.loc["2025-07-01", "cutoff_utc"] == pd.Timestamp("2025-06-30T23:00Z")
    assert out.loc["2025-07-02", "bsuos_fc_daily_cost_gbpm"] == 10.0
    mod.assert_asof(out.reset_index())
