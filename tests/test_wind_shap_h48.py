import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("wind_shap", ROOT / "src" / "132_wind_shap_h48.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_shap_explanation_is_limited_to_a_fixed_sample_size():
    assert module.MAX_EXPLAIN_ROWS == 2_000
