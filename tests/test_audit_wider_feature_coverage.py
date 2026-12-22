import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("coverage", ROOT / "src" / "238_audit_wider_feature_coverage.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_audit_reports_training_boundary_after_365_valid_rows():
    dates = pd.date_range("2023-01-01", periods=366)
    columns = sorted({column for block in mod.BLOCKS.values() for column in block})
    data = pd.DataFrame({"date": dates, **{column: 1.0 for column in columns}})
    result = mod.audit(data)
    row = result.loc[result["feature_set"] == "core"].iloc[0]
    assert row["eligible_days"] == 366
    assert row["maximum_possible_scored_days_after_365_train_days"] == 1
    assert row["first_possible_forecast_date_after_365_train_days"] == "2024-01-01"
