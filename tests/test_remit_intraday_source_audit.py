import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "171_audit_remit_intraday_source.py"
SPEC = importlib.util.spec_from_file_location("remit_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_classify_remit_schema_provisionally_passes_required_timestamps():
    result = MODULE.classify_schema({"publishTime", "revisionNumber", "eventStartTime", "eventEndTime", "unavailableCapacity"})
    assert result["schema_status"] == "provisional_pass"
    assert result["revision_reconstruction_required"] is True


def test_classify_rejects_schema_without_publish_time():
    result = MODULE.classify_schema({"eventStartTime", "eventEndTime", "unavailableCapacity"})
    assert result["schema_status"] == "reject"
