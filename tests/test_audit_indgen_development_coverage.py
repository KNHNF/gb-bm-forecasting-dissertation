import importlib.util
from pathlib import Path

import pandas as pd
import pytest

script = Path(__file__).resolve().parents[1] / "src" / "157_audit_indgen_development_coverage.py"
spec = importlib.util.spec_from_file_location("indgen_coverage", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "delivery_date": ["2024-01-01", "2024-01-01"],
        "boundary": ["a", "b"],
        "settlementPeriod": [1, 1],
        "publishTime": ["2023-12-31T23:45:00Z", "2023-12-31T23:45:00Z"],
        "forecast_cutoff_utc": ["2024-01-01T00:00:00Z", "2024-01-01T00:00:00Z"],
        "indicatedMargin": [100, 200],
    })


def test_validate_returns_daily_coverage():
    daily = module.validate(valid_frame())
    assert daily.loc[0, "rows"] == 2
    assert daily.loc[0, "boundaries"] == 2


def test_validate_rejects_post_cutoff_record():
    frame = valid_frame()
    frame.loc[0, "publishTime"] = "2024-01-01T00:01:00Z"
    with pytest.raises(ValueError, match="post-cut-off"):
        module.validate(frame)
