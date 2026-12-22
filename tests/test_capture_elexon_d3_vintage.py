import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("capture_vintage", ROOT / "src" / "232_capture_elexon_d3_vintage.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_london_cutoff_is_dst_aware():
    assert mod.london_cutoff_utc("2026-06-01") == datetime(2026, 5, 31, 23, tzinfo=UTC)
    assert mod.london_cutoff_utc("2026-12-01") == datetime(2026, 12, 1, 0, tzinfo=UTC)


def test_capture_window_is_strictly_before_cutoff():
    cutoff = mod.london_cutoff_utc("2026-06-01")
    mod.capture_window("2026-06-01", cutoff - timedelta(minutes=1))
    with pytest.raises(ValueError, match="strictly before"):
        mod.capture_window("2026-06-01", cutoff)
    with pytest.raises(ValueError, match="too early"):
        mod.capture_window("2026-06-01", cutoff - timedelta(minutes=16))


def test_capture_writes_immutable_manifest(tmp_path):
    payload = json.dumps({"data": [{"id": 1}]}).encode("utf-8")
    cutoff = mod.london_cutoff_utc("2026-06-01")
    manifest_path = mod.capture("2026-06-01", cutoff - timedelta(minutes=1), tmp_path, fetcher=lambda _: payload)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["settlement_date"] == "2026-05-29"
    assert {entry["source"] for entry in manifest["sources"]} == {"ebocf_offer", "ebocf_bid", "disbsad", "system_prices"}
    with pytest.raises(FileExistsError):
        mod.capture("2026-06-01", cutoff - timedelta(minutes=1), tmp_path, fetcher=lambda _: payload)
