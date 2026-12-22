"""The verifier catches tampering, and every live adapter refuses a capture started at or after London D0 (for example 00:05). No network."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
def load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "src" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
V = load("v269", "269_verify_prospective_evidence.py"); C = load("c254", "254_live_manifest_common.py")
D = "2027-03-28"; CUT = pd.Timestamp("2027-03-28T00:00Z")

def build(tmp_path):
    pay = tmp_path / "pay"; cap = CUT - pd.Timedelta(minutes=10)
    for src in ["dgws_ndf", "windfor", "dc_4day", "gas_sap", "ic_trades", "school_holidays"]:
        C.write_manifest(D, src, src.encode(), {f"{src}_v": 1.0}, CUT - pd.Timedelta(hours=3), cap, out_root=pay)
    return pay

def test_verifier_passes_clean_manifests_and_flags_tampering(tmp_path):
    pay = build(tmp_path)
    r = V.verify(D, pay=pay, snap=tmp_path / "snap", res=tmp_path / "res")
    assert all(ok for n, ok, _ in r if "snapshot" not in n and "forecast" not in n)
    (pay / D / "gas_sap.raw").write_bytes(b"changed")
    r = V.verify(D, pay=pay, snap=tmp_path / "snap", res=tmp_path / "res")
    assert any((not ok) and "gas_sap raw file hash" in n for n, ok, _ in r)

def test_verifier_flags_manifest_captured_after_cutoff(tmp_path):
    pay = build(tmp_path); p = pay / D / "windfor.manifest.json"; x = json.loads(p.read_text())
    x["captured_at_utc"] = (CUT + pd.Timedelta(minutes=5)).isoformat(); p.write_text(json.dumps(x))
    r = V.verify(D, pay=pay, snap=tmp_path / "snap", res=tmp_path / "res")
    assert any((not ok) and "captured before cut-off" in n for n, ok, _ in r)

@pytest.mark.parametrize("late", ["2027-03-28T00:05Z", "2027-03-28T00:00Z"])
def test_common_guard_refuses_capture_at_or_after_cutoff(late):
    with pytest.raises(ValueError, match="before London D0"):
        C.guard_live_window(D, now=late)

def test_manifest_writer_refuses_capture_after_cutoff(tmp_path):
    with pytest.raises(ValueError, match="at or after London D0"):
        C.write_manifest(D, "x", b"x", {"v": 1.0}, CUT - pd.Timedelta(hours=1), CUT + pd.Timedelta(minutes=5), out_root=tmp_path)
