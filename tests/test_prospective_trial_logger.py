import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("trial_logger", ROOT / "src" / "133_prospective_trial_logger.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def valid_frame():
    return pd.DataFrame({
        "settlementDate": ["2026-01-01"] * 3,
        "settlementPeriod": [1, 2, 3],
        "point_forecast_gbp": [1.0, 2.0, 3.0],
        "risk_probability": [0.1, 0.8, 0.5],
        "forecast_cutoff_utc": ["2026-01-01T00:00:00Z"] * 3,
        "captured_at_utc": ["2026-01-01T00:15:00Z"] * 3,
        "source_manifest_sha256": ["a" * 64] * 3,
        "model_version": ["frozen-h48-v1"] * 3,
    })


def test_logger_derives_exactly_two_alerts():
    output = module.validate_trial_input(valid_frame())
    assert output["spike_warning"].sum() == 2
    assert output.loc[output["settlementPeriod"] == 2, "spike_warning"].iloc[0]


def test_logger_rejects_duplicate_trial_date(tmp_path):
    output = module.validate_trial_input(valid_frame())
    path = tmp_path / "trial.csv"
    module.append_trial(output, path)
    with pytest.raises(ValueError, match="already exists"):
        module.append_trial(output, path)


def test_logger_rejects_snapshot_before_cutoff():
    frame = valid_frame()
    frame["captured_at_utc"] = "2025-12-31T00:00:00Z"
    with pytest.raises(ValueError, match="at or after its stated cutoff"):
        module.validate_trial_input(frame)


def test_logger_rejects_non_day_ahead_cutoff():
    frame = valid_frame()
    frame["forecast_cutoff_utc"] = "2025-12-31T00:00:00Z"
    with pytest.raises(ValueError, match="midnight UTC at the start of delivery day"):
        module.validate_trial_input(frame)
