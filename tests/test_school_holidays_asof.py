import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("sh", ROOT / "src" / "200_fetch_school_holidays.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_national_share_weights_and_labels():
    raw = pd.DataFrame({"Local_Authority": ["A", "B", "A"], "Multiplier": ["0.6", "0.4", "0.6"],
                        "Date": ["2025-07-25", "2025-07-25", "2025-07-26"], "School_Holiday": [1.0, 0.0, 1.0]})
    out = mod.national_share(raw)
    assert abs(out.loc[out["delivery_date"] == "2025-07-25", "school_holiday_share"].iloc[0] - 0.6) < 1e-9
    assert (out["cutoff_rule"] == "headline_london_D0").all()
    assert (out["asof_basis"] == "calendar_known_in_advance").all()


def test_cutoff_helper_dst():
    cut = mod.delivery_cutoff_utc(["2025-03-30", "2025-03-31", "2025-10-26", "2025-10-27"])
    assert list(cut) == [pd.Timestamp("2025-03-30T00:00Z"), pd.Timestamp("2025-03-30T23:00Z"),
                         pd.Timestamp("2025-10-25T23:00Z"), pd.Timestamp("2025-10-27T00:00Z")]
