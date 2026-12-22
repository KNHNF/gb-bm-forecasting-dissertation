import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("adaptive", ROOT / "src" / "27_neso_adaptive_ensemble.py")
adaptive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adaptive)


def test_choose_weight_prefers_more_accurate_embedded_forecast():
    history = pd.DataFrame({
        "actual": np.arange(20, dtype=float),
        "pred_embedded_xgb": np.arange(20, dtype=float) + 1.0,
        "pred_lag1": np.arange(20, dtype=float) + 5.0,
    })

    assert adaptive.choose_weight(history) == 1.0


def test_evaluate_adaptive_uses_only_prior_history():
    calibration = pd.DataFrame({
        "actual": np.arange(70, dtype=float),
        "pred_embedded_xgb": np.arange(70, dtype=float) + 1.0,
        "pred_lag1": np.arange(70, dtype=float) + 5.0,
    })
    holdout = pd.DataFrame({
        "actual": [70.0], "pred_embedded_xgb": [71.0], "pred_lag1": [75.0],
    })

    result = adaptive.evaluate_adaptive(calibration, holdout)

    assert result.loc[0, "embedded_weight"] == 1.0
    assert result.loc[0, "pred_adaptive_ensemble"] == 71.0
