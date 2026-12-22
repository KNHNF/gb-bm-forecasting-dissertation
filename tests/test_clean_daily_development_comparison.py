import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("comparison", ROOT / "src" / "235_clean_daily_development_comparison.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def test_align_requires_identical_actuals():
    rows = pd.DataFrame({"date": ["2025-01-01", "2025-01-01"], "actual_gbp": [1.0, 2.0], "prediction_gbp": [1.0, 1.0], "group": ["core", "wider"], "arm": ["ridge", "ridge"]})
    try:
        mod.align(rows, "core", "ridge", "wider", "ridge")
        assert False
    except ValueError:
        pass

def test_dm_and_holm_are_bounded():
    stat, p = mod.dm_absolute_error(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert stat == 0.0 and p == 1.0
    assert all(0 <= x <= 1 for x in mod.holm([0.01, 0.04, 0.2]))
