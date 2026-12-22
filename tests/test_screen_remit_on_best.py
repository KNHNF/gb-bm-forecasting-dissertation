import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
s = importlib.util.spec_from_file_location("s225", ROOT / "src" / "225_screen_remit_on_best.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)

def test_remit_row_strictly_before_d0_cutoff():
    start = pd.Timestamp("2024-06-29T00:00Z")
    cut = pd.date_range(start, periods=48 * 3, freq="30min")
    sp = pd.DataFrame({"cutoff_utc": cut, "unavailable_mw_capped": range(len(cut)), "active_asset_count": 1})
    out = m.remit_daily(sp, [pd.Timestamp("2024-07-01")])  # D0 cut-off 2024-06-30T23:00Z (BST)
    assert out.loc[0, "source_available_at_utc"] == pd.Timestamp("2024-06-30T22:30Z")
    assert out.loc[0, "remit_unavail_change_24h_mw"] == 48

def test_no_data_outside_coverage():
    sp = pd.DataFrame({"cutoff_utc": pd.date_range("2024-01-01T00:00Z", periods=96, freq="30min"), "unavailable_mw_capped": 1.0, "active_asset_count": 1})
    out = m.remit_daily(sp, [pd.Timestamp("2024-03-01")])
    assert out[m.FREMIT].isna().all(axis=None)
