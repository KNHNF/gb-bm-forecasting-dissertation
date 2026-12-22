import importlib.util
from pathlib import Path

import pandas as pd

script = Path(__file__).resolve().parents[1] / "src" / "164_daily_model_regime_coverage.py"
spec = importlib.util.spec_from_file_location("regime_coverage", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_prepare_development_excludes_frozen_holdout_and_incomplete_rows():
    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-26", periods=5, freq="D"),
        "is_feature_complete": [True, False, True, True, True],
    })
    result = module.prepare_development(frame, pd.Timestamp("2025-01-29"))
    assert result["date"].tolist() == [pd.Timestamp("2025-01-26"), pd.Timestamp("2025-01-28")]


def test_unavailable_periods_are_explicitly_recorded():
    assert "Pre-COVID\n(2019)" in module.UNAVAILABLE_WINDOWS
    assert "Energy crisis\n(2022)" in module.UNAVAILABLE_WINDOWS
