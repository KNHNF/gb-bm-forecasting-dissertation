import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("br", ROOT / "src" / "198_fetch_br_requirement_forecast.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw():
    return pd.DataFrame({
        "Forecast produced on": ["2025-10-24", "2025-10-26"],
        "Service Delivery Date": ["2025-10-26", "2025-10-26"],
        "Service Window": ["1", "1"], "Forecast type": ["Dayahead", "Dayahead"],
        "Positive Balancing Reserve Requirement MW": [400, 999],
        "Negative Balancing Reserve Requirement MW": [300, 999],
    })


def test_clock_change_day_cutoff_and_exclusion():
    out = mod.asof_features(mod.clean(_raw()))
    row = out.iloc[0]
    assert row["cutoff_utc"] == pd.Timestamp("2025-10-25T23:00Z")   # fall-back day starts in BST
    assert row["br_pos_req_max_mw"] == 400                           # produced on D rejected
    mod.assert_asof(out)
