import importlib.util
from pathlib import Path

import pandas as pd

script = Path(__file__).resolve().parents[1] / "src" / "155_audit_neso_operational_forecast_candidates.py"
spec = importlib.util.spec_from_file_location("neso_operational_audit", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_timestamped_daily_forecast_passes_h48_gate():
    frame = pd.DataFrame({"Publish Date": ["2024-01-01"], "Date": ["2024-01-02"]})
    result = module.audit_frame(
        "opmr", frame, {"publish_column": "Publish Date", "delivery_column": "Date", "purpose": "test"}, "abc"
    )
    assert result["h48_eligible_rows"] == 1
    assert result["status"] == "pass historic timing audit"


def test_undated_forecast_is_rejected_even_when_delivery_date_exists():
    frame = pd.DataFrame({"Date": ["2024-01-03"], "value": [1]})
    result = module.audit_frame(
        "undated", frame, {"publish_column": None, "delivery_column": "Date", "purpose": "test"}, "abc"
    )
    assert result["h48_eligible_rows"] == 0
    assert result["status"] == "reject, no per-record publication timestamp"
