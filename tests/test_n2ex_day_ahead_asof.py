import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("n2", ROOT / "src" / "205_fetch_n2ex_day_ahead.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw(day, n=24, base=50.0):
    return pd.DataFrame({"Date": day, "Delivery Period": [f"{h % 24:02d}:00 - {(h + 1) % 24:02d}:00" for h in range(n)],
                         "Price": [base + h for h in range(n)]})


def test_d_minus_1_only_bst():
    out = mod.asof_features(mod.daily(pd.concat([_raw("2025-07-01"), _raw("2025-07-02", base=-30)]))).set_index("delivery_date")
    assert out.loc["2025-07-02", "d1_n2ex_mean"] == 61.5          # prices of 1 Jul, not 2 Jul
    assert str(out.loc["2025-07-02", "source_date"].date()) == "2025-07-01"
    assert out.loc["2025-07-03", "d1_n2ex_neg_hours"] == 24
    assert out.loc["2025-07-02", "cutoff_utc"] == pd.Timestamp("2025-07-01T23:00Z")
    mod.assert_asof(out.reset_index())


def test_clock_change_days_hours_and_cutoff():
    out = mod.asof_features(mod.daily(pd.concat([_raw("2025-03-30", 23), _raw("2025-10-26", 25)]))).set_index("delivery_date")
    assert out.loc["2025-03-31", "d1_n2ex_n_hours"] == 23
    assert out.loc["2025-10-27", "d1_n2ex_n_hours"] == 24        # duplicate 01:00 hour label is de-duplicated
    assert out.loc["2025-10-27", "cutoff_utc"] == pd.Timestamp("2025-10-27T00:00Z")
    mod.assert_asof(out.reset_index())
