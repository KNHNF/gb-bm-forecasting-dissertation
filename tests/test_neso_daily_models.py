import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("neso_models", ROOT / "src" / "19_neso_daily_models.py")
models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(models)


def test_evaluate_matches_known_error():
    result = models.evaluate(np.array([10.0, 20.0]), np.array([8.0, 23.0]), "test")
    assert result["MAE"] == 2.5
    assert result["RMSE"] == np.sqrt(6.5)
