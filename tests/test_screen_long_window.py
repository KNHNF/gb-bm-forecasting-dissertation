import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("s214", ROOT / "src" / "214_screen_sources_long_window_ridge_compact.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def test_holdout_excluded():
    d = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=1000), "is_feature_complete_x": True})
    dev, start = mod.split(d)
    assert dev["date"].max() < start and len(dev) == 635

def test_compact_sets_and_no_short_lags():
    v = mod.variants("cost")
    assert all(2 <= len(c) <= 4 for _, c in mod.SRC.values())
    assert len(v) == 8 and v["base"] == mod.base_cols("cost")
    for cols in v.values():
        assert not any(("lag1_" in c) or ("lag7_" in c) or c.startswith("audit_") for c in cols)
