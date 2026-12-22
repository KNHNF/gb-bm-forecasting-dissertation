import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "cautious_correction", ROOT / "src" / "129_cautious_correction_h48.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_capped_adjustment_limits_large_proposals():
    capped = module.capped_adjustment(np.array([1_000_000.0, -1_000_000.0]), np.array([100_000.0, 100_000.0]))
    assert np.allclose(capped, [25_000.0, -25_000.0])


def test_simulation_does_not_use_future_residuals_for_first_scored_date():
    dates = pd.date_range("2025-01-01", periods=32, freq="D")
    rows = []
    for date in dates:
        for period in (1, 2):
            rows.append({
                "settlementDate": date, "settlementPeriod": period,
                "approx_cost_gbp": 100.0, "wind": 100.0, "signed_error_gbp": 0.0,
                "wind_forecast_mean_mw": 5000.0, "hour": period,
                "day_of_week": date.dayofweek, "month": date.month, "season": 1,
            })
    frame = pd.DataFrame(rows)
    altered = frame.copy()
    altered.loc[altered["settlementDate"] == dates[-1], "signed_error_gbp"] = 1_000_000.0
    first_original = module.simulate(frame).query("settlementDate == @dates[30]")
    first_altered = module.simulate(altered).query("settlementDate == @dates[30]")
    assert np.allclose(first_original["rolling_period_bias"], first_altered["rolling_period_bias"])
    assert np.allclose(first_original["learned_shrunk_residual"], first_altered["learned_shrunk_residual"])
