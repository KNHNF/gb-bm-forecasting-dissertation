import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("screen", ROOT / "src" / "234_clean_daily_development_screen.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_exposed_dates_are_removed_before_any_screening():
    frame = pd.DataFrame({"date": ["2025-09-27", "2025-09-28"], mod.TARGET: [1.0, 2.0]})
    out = mod.validate_frame(frame)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2025-09-27"]


def test_forbidden_market_outcome_column_fails():
    frame = pd.DataFrame({"date": ["2025-09-27"], mod.TARGET: [1.0], "d3_niv_abs_mean_mwh": [2.0]})
    with pytest.raises(ValueError, match="forbidden"):
        mod.validate_frame(frame)


def test_training_rows_obey_fifteen_day_embargo():
    rows = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=60), mod.TARGET: 1.0})
    start = pd.Timestamp("2024-02-20")
    train = mod.training_rows(rows, start)
    assert train["date"].max() == start - pd.Timedelta(days=mod.PUB_LAG_DAYS)


def test_group_has_no_cost_feature():
    assert not any("cost" in column for columns, _ in mod.GROUPS.values() for column in columns)
