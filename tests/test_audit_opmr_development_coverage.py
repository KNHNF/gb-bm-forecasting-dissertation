import importlib.util
from pathlib import Path

import pandas as pd

script = Path(__file__).resolve().parents[1] / "src" / "158_audit_opmr_development_coverage.py"
spec = importlib.util.spec_from_file_location("opmr_coverage", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_select_as_of_uses_latest_issue_before_delivery_day():
    frame = pd.DataFrame({
        "Publish Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "Date": ["2024-01-03", "2024-01-03", "2024-01-03"],
    })
    selected = module.select_as_of(frame, "2024-01-03", "2024-01-03")
    assert selected.iloc[0]["Publish Date"] == pd.Timestamp("2024-01-02")
