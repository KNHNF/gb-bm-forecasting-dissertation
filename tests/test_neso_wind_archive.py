import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("neso_wind", ROOT / "src" / "16_fetch_neso_day_ahead_wind.py")
wind = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wind)


def test_select_ex_ante_rejects_late_publication_and_keeps_latest_eligible():
    rows = pd.DataFrame({
        "Date": ["2024-01-02", "2024-01-02", "2024-01-02"],
        "Settlement_period": [1, 1, 2],
        "Incentive_forecast": [100, 200, 300],
        "Capacity": [500, 500, 500],
        "Forecast_Timestamp": [
            "2024-01-01T09:00:00Z", "2024-01-02T09:00:00Z", "2024-01-01T10:00:00Z",
        ],
    })
    selected = wind.select_ex_ante(rows)

    assert len(selected) == 2
    assert selected.loc[selected["Settlement_period"] == 1, "Incentive_forecast"].iloc[0] == 100
    assert selected["available_at_cutoff"].all()
