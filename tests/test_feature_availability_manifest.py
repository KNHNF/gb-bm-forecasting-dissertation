import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "availability_manifest", ROOT / "src" / "101_feature_availability_manifest.py"
)
availability_manifest = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(availability_manifest)


def test_h48_accepts_calendar_and_sufficient_lag():
    manifest = availability_manifest.build_manifest(["month", "niv_lag48"], horizon=48)
    assert manifest["status"].tolist() == ["PASS", "PASS"]


def test_h48_rejects_same_day_and_malformed_lag():
    manifest = availability_manifest.build_manifest(
        ["niv_lag1", "temperature_lag1d"], horizon=48
    )
    assert manifest["status"].tolist() == ["FAIL", "FAIL"]


def test_manifest_fails_closed_for_unclassified_feature():
    manifest = availability_manifest.build_manifest(["new_external_signal"], horizon=48)
    assert manifest.loc[0, "status"] == "FAIL"
