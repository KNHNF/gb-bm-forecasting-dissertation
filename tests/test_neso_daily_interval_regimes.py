import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("neso_regimes", ROOT / "src" / "22_neso_daily_interval_regimes.py")
regimes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(regimes)


def test_coverage_rows_counts_every_group():
    frame = pd.DataFrame({
        "actual_neso_daily_cost_gbp": [1.0, 3.0, 5.0, 7.0],
        "xgb_lower_80": [0.0, 2.0, 4.0, 6.0],
        "xgb_upper_80": [2.0, 4.0, 6.0, 6.5],
        "regime": ["low", "low", "high", "high"],
    })
    rows = regimes.coverage_rows(frame, "xgb", 80, "regime")
    assert sum(row["n_days"] for row in rows) == 4
    assert next(row for row in rows if row["regime"] == "high")["coverage"] == 0.5