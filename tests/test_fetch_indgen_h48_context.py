import importlib.util
from datetime import date
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[1] / "src" / "156_fetch_indgen_h48_context.py"
spec = importlib.util.spec_from_file_location("indgen_h48_context", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_select_target_rows_uses_d1_cutoff_and_excludes_other_days():
    rows = [
        {"settlementDate": "2025-01-03", "publishTime": "2025-01-01T23:47:00Z", "generationType": "wind"},
        {"settlementDate": "2025-01-04", "publishTime": "2025-01-01T23:47:00Z", "generationType": "wind"},
    ]
    cutoff = module.cutoff_for(date(2025, 1, 3))
    selected = module.select_target_rows(rows, date(2025, 1, 3), cutoff)
    assert len(selected) == 1
    assert selected[0]["forecast_cutoff_utc"] == "2025-01-02T00:00:00+00:00"


def test_select_target_rows_rejects_late_target_day_value():
    rows = [{"settlementDate": "2025-01-03", "publishTime": "2025-01-02T00:01:00Z"}]
    with pytest.raises(ValueError, match="after the h=48 cut-off"):
        module.select_target_rows(rows, date(2025, 1, 3), module.cutoff_for(date(2025, 1, 3)))
