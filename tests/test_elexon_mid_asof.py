import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("mid", ROOT / "src" / "203_fetch_elexon_mid.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw(day: str, n_sp: int = 48):
    start = pd.Timestamp(day).tz_localize("Europe/London").tz_convert("UTC")
    rows = []
    for sp in range(1, n_sp + 1):
        t = start + pd.Timedelta(minutes=30 * (sp - 1))
        rows.append({"startTime": t.isoformat(), "settlementDate": day, "settlementPeriod": sp,
                     "dataProvider": "APXMIDP", "price": float(sp), "volume": 10.0})
        rows.append({"startTime": t.isoformat(), "settlementDate": day, "settlementPeriod": sp,
                     "dataProvider": "N2EXMIDP", "price": 0.0, "volume": 0.0})
    return pd.DataFrame(rows)


def test_d1_excludes_late_periods_bst():
    raw = pd.concat([_raw("2025-07-01"), _raw("2025-07-02")])
    out = mod.asof_features(mod.clean(raw), ["2025-07-03"]).iloc[0]
    assert out["mid_d1_n_sp"] == 46                     # SP47/48 not available before 00:00 BST
    assert out["mid_d2_n_sp"] == 48
    assert out["mid_d1_vwap"] == sum(range(1, 47)) / 46  # zero-volume N2EX rows do not dilute VWAP
    assert out["cutoff_utc"] == pd.Timestamp("2025-07-02T23:00Z")
    mod.assert_asof(mod.asof_features(mod.clean(raw), ["2025-07-03"]))


def test_short_and_long_clock_change_days():
    raw = pd.concat([_raw("2025-03-30", 46), _raw("2025-10-26", 50), _raw("2025-10-25")])
    out = mod.asof_features(mod.clean(raw), ["2025-03-31", "2025-10-27"]).set_index("delivery_date")
    assert out.loc["2025-03-31", "mid_d1_n_sp"] == 44
    assert out.loc["2025-10-27", "mid_d1_n_sp"] == 48
    assert out.loc["2025-10-27", "cutoff_utc"] == pd.Timestamp("2025-10-27T00:00Z")
    mod.assert_asof(out.reset_index())
