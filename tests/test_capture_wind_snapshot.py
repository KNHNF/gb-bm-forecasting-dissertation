import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "140_capture_wind_snapshot.py"
SPEC = importlib.util.spec_from_file_location("capture", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_select_snapshot_keeps_latest_pre_cutoff_record_per_period():
    rows = [
        {"Date": "2026-10-16", "Settlement_Period": 1, "Wind_Forecast": 10, "ForecastDatetime": "2026-10-14T00:00:00Z"},
        {"Date": "2026-10-16", "Settlement_Period": 1, "Wind_Forecast": 20, "ForecastDatetime": "2026-10-15T12:00:00Z"},
        {"Date": "2026-10-16", "Settlement_Period": 2, "Wind_Forecast": 30, "ForecastDatetime": "2026-10-16T01:00:00Z"},
    ]
    output = MODULE.select_snapshot(rows, pd.Timestamp("2026-10-16"), pd.Timestamp("2026-10-16T00:00:00Z"))
    assert output["Wind_Forecast"].tolist() == [20]
