import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("neso_baselines", ROOT / "src" / "18_neso_daily_baselines.py")
baselines = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baselines)


def test_baseline_metrics_are_exact_for_known_errors():
    actual = np.array([10.0, 20.0])
    predicted = np.array([8.0, 23.0])
    result = baselines.evaluate(actual, predicted, "test")

    assert result["MAE"] == 2.5
    assert result["RMSE"] == np.sqrt(6.5)
