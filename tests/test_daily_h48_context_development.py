import importlib.util
from pathlib import Path

import pandas as pd
import pytest

script = Path(__file__).resolve().parents[1] / "src" / "150_build_daily_h48_context_development.py"
spec = importlib.util.spec_from_file_location("daily_h48_context_development", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def valid_context() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    return pd.DataFrame({
        "delivery_date": dates,
        "forecast_cutoff_utc": (dates - pd.Timedelta(days=1)).tz_localize("UTC"),
        "demand_rows": 1,
        "demand_publish_time": (dates - pd.Timedelta(days=1, hours=6)).tz_localize("UTC"),
    })


def test_validation_accepts_full_h48_context():
    module.validate(valid_context())


def test_validation_rejects_late_publication():
    context = valid_context()
    context.loc[0, "demand_publish_time"] = pd.Timestamp("2024-01-01T00:01:00Z")
    with pytest.raises(ValueError, match="late publication"):
        module.validate(context)
