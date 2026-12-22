import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "170_audit_physical_notification_source.py"
SPEC = importlib.util.spec_from_file_location("physical_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_classify_rejects_delivery_intervals_without_publish_timestamp():
    result = MODULE.classify_schema({"dataset", "settlementDate", "timeFrom", "timeTo", "levelFrom", "levelTo"})
    assert result["has_delivery_interval"] is True
    assert result["has_publication_timestamp"] is False
    assert result["intraday_retrospective_status"] == "reject"


def test_classify_would_identify_a_publication_timestamp():
    result = MODULE.classify_schema({"settlementDate", "timeFrom", "timeTo", "publishTime"})
    assert result["has_publication_timestamp"] is True
