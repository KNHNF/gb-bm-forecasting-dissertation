import importlib.util
from pathlib import Path

import pandas as pd

MODULE = Path(__file__).parents[1] / "src" / "216_capture_remaining_p95_action_ledgers.py"
SPEC = importlib.util.spec_from_file_location("capture_ledgers", MODULE)
CAPTURE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(CAPTURE)


def test_p95_cases_contains_only_p95_labels(monkeypatch):
    labels = pd.DataFrame({
        "settlementDate": ["2024-01-01", "2024-01-01", "2024-01-02"],
        "settlementPeriod": [2, 1, 1],
        "proxy_spike_p95": [True, False, True],
    })
    monkeypatch.setattr(CAPTURE.pd, "read_parquet", lambda _: labels)
    result = CAPTURE.p95_cases()
    assert result[["settlementDate", "settlementPeriod"]].values.tolist() == [
        [pd.Timestamp("2024-01-01"), 2], [pd.Timestamp("2024-01-02"), 1]
    ]


def test_capture_case_skips_existing_immutable_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(CAPTURE, "RAW", tmp_path)
    path = CAPTURE.raw_path("2024-01-01", 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    result = CAPTURE.capture_case(pd.Series({"settlementDate": "2024-01-01", "settlementPeriod": 2}))
    assert result["status"] == "already_captured"
