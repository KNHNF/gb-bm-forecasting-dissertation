import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("neso_comparison", ROOT / "src" / "20_neso_daily_model_comparison.py")
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


def test_compare_returns_all_daily_comparisons():
    actual = np.arange(20, dtype=float)
    ridge = actual + np.tile([1.0, 2.0], 10)
    xgb = actual + np.tile([2.0, 1.0, 3.0, 2.0], 5)
    lag1 = actual + 4.0
    result = comparison.compare(actual, ridge, xgb, lag1)

    assert result.loc[0, "n_days"] == 20
    assert result.loc[0, "comparison"] == "ridge_daily_vs_xgb_daily"
    assert result["comparison"].tolist() == [
        "ridge_daily_vs_xgb_daily",
        "ridge_daily_vs_lag1_daily",
        "xgb_daily_vs_lag1_daily",
    ]
    assert "mean_absolute_loss_difference" in result
