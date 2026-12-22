"""Synthetic end-to-end test: adapter manifests -> 249 merge -> 244 forecast -> saved outcome -> 246 score.
tmp paths and synthetic data only; no network, no historical parquet, no holdout."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
def load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "src" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
C, DC, SAP, IC, SH = (load(n, f) for n, f in [("lmc", "254_live_manifest_common.py"), ("dc", "255_capture_dc_4day_manifest.py"),
                       ("sap", "256_capture_gas_sap_manifest.py"), ("ic", "257_capture_ic_trades_manifest.py"), ("sh", "258_capture_school_holiday_manifest.py")])
MERGE, WRITE, SCORE = load("m249", "249_merge_clean_snapshot_evidence.py"), load("w244", "244_write_prospective_clean_forecast.py"), load("s246", "246_score_prospective_clean_forecast.py")
D = "2027-03-28"  # spring-forward delivery day; London D0 = 2027-03-28T00:00Z (GMT)
CUT = pd.Timestamp("2027-03-28T00:00Z"); CAP = CUT - pd.Timedelta(hours=2)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ckan = lambda r: json.dumps({"result": {"records": r}}).encode()

def manifests(root):
    efa = {f"EFA_{i}": 10.0 * i for i in range(1, 7)}
    out = [DC.capture(D, ckan([{"Forecast_Created": "2027-03-27", "Forecast_Target_Date": D, "Service_Type": s, **efa} for s in ("DC-H", "DC-L")]), CAP, root),
           SAP.capture(D, (b"Applicable At,Applicable For,Value\n26/03/2027 12:40:00,25/03/2027,3.1\n27/03/2027 12:40:00,26/03/2027,3.3\n"), CAP, root),
           IC.capture(D, ckan([{"Published DateTime": "2027-03-27T09:00:00", "Start Time": "2027-03-27T12:00:00", "Buy Sell": "Buy", "Volume Required": 150}]), CAP, root),
           SH.capture(D, ckan([{"Date": D, "Local_Authority": "A", "Multiplier": 1.0, "School_Holiday": 0}]), "2027-03-01T09:00Z", CAP, root),
           C.write_manifest(D, "windfor_earliest_synth", b'{"synthetic":1}', {"wind_da_earliest_mw": 8000}, CUT - pd.Timedelta(hours=10), CAP, out_root=root),
           C.write_manifest(D, "dgws_ndf_synth", b'{"synthetic":2}', {"da_solar_mean_mw": 900, "da_solar_peak_mw": 3000, "da_wind_dgws_mean_mw": 7000,
                            "da_wind_dgws_peak_mw": 9000, "ndf_mean_mw": 25000, "ndf_peak_mw": 31000, "ndf_min_mw": 19000}, CUT - pd.Timedelta(hours=9), CAP, out_root=root)]
    return [str(p) for p in out]

def history():
    rng = np.random.default_rng(0); dates = pd.date_range("2025-01-01", periods=500)
    h = pd.DataFrame({f: rng.normal(size=len(dates)) for f in WRITE.FEATURES}); h["date"] = dates
    h[WRITE.TARGET] = 3e6 + 1e5 * h["ndf_mean_mw"] + rng.normal(scale=1e4, size=len(dates)); return h

@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    for mod, attr, sub in [(MERGE, "OUT", "snapshots"), (WRITE, "RESULTS", "results"), (WRITE, "PROC", "proc"), (SCORE, "RESULTS", "results")]:
        (tmp_path / sub).mkdir(exist_ok=True); monkeypatch.setattr(mod, attr, tmp_path / sub)
    history().to_parquet(tmp_path / "proc" / "clean_daily_development_features.parquet")
    paths = manifests(tmp_path / "payloads")
    MERGE.main(D, paths); snap = tmp_path / "snapshots" / D / "snapshot.json"
    WRITE.main(snap); fc = tmp_path / "results" / f"244_prospective_clean_forecast_{D}.json"
    return tmp_path, paths, snap, fc

def outcome(tmp, published="2027-04-08T10:00Z", name="outcome.json"):
    p = tmp / name; p.write_text(json.dumps({"delivery_date": D, "official_neso_daily_cost_gbp": 3.2e6, "outcome_published_at_utc": published})); return p

def test_hashes_and_timestamps_carry_through(pipeline):
    tmp, paths, snap, fc = pipeline
    s = json.loads(snap.read_text()); f = json.loads(fc.read_text())
    assert s["cutoff_utc"] == CUT.isoformat() and s["captured_at_utc"] == CAP.isoformat()
    by_src = {e["source"]: e for e in s["source_evidence"]}
    for p in paths:
        m = json.loads(Path(p).read_text()); e = m["sources"][0]
        assert by_src[e["source"]]["raw_sha256"] == e["raw_sha256"] == sha(Path(p).parent / e["raw_file"])
        assert pd.Timestamp(by_src[e["source"]]["source_available_at_utc"]) < CUT
    assert s["sap_latest_p_kwh"] == 3.3 and s["ic_trades_dm1_count"] == 1.0
    assert f["snapshot_sha256"] == sha(snap) and f["cutoff_utc"] == CUT.isoformat()
    assert pd.Timestamp(f["forecast_created_at_utc"]) < CUT
    o = outcome(tmp); SCORE.main(fc, o, snap)
    r = json.loads((tmp / "results" / f"246_prospective_score_{D}.json").read_text())
    assert r["forecast_sha256"] == sha(fc) and r["outcome_sha256"] == sha(o) and r["snapshot_sha256"] == sha(snap)
    assert r["cutoff_utc"] == CUT.isoformat() and set(r["absolute_errors_gbp"]) == {"ridge", "hist_gradient_boosting"}

def test_score_refuses_outcome_published_before_delivery_day_ends(pipeline):
    tmp, _, snap, fc = pipeline
    for bad in ["2027-03-28T22:59Z", "2027-03-27T12:00Z"]:  # D ends at 2027-03-28T23:00Z (BST after spring change)
        with pytest.raises(ValueError, match="before the delivery day ended"):
            SCORE.main(fc, outcome(tmp, bad, f"o_{bad[:13]}.json"), snap)
    p = tmp / "nots.json"; p.write_text(json.dumps({"delivery_date": D, "official_neso_daily_cost_gbp": 1.0}))
    with pytest.raises(ValueError, match="no publication timestamp"):
        SCORE.main(fc, p, snap)
    assert not (tmp / "results" / f"246_prospective_score_{D}.json").exists()

def test_score_refuses_forecast_created_at_or_after_cutoff_or_tampered(pipeline):
    tmp, _, snap, fc = pipeline; f = json.loads(fc.read_text())
    late = tmp / "late.json"; late.write_text(json.dumps({**f, "forecast_created_at_utc": CUT.isoformat()}))
    with pytest.raises(ValueError, match="at or after its cut-off"):
        SCORE.main(late, outcome(tmp), None)
    shifted = tmp / "shift.json"; shifted.write_text(json.dumps({**f, "cutoff_utc": "2027-03-28T01:00:00+00:00"}))
    with pytest.raises(ValueError, match="not London D0"):
        SCORE.main(shifted, outcome(tmp), None)
    other = tmp / "snap2.json"; other.write_text(snap.read_text() + " ")
    with pytest.raises(ValueError, match="Snapshot hash"):
        SCORE.main(fc, outcome(tmp), other)

def test_merge_refuses_late_source_and_missing_feature(tmp_path, monkeypatch):
    monkeypatch.setattr(MERGE, "OUT", tmp_path / "snap")
    paths = manifests(tmp_path / "p")
    bad = json.loads(Path(paths[0]).read_text()); bad["sources"][0]["source_available_at_utc"] = CUT.isoformat()
    bp = Path(paths[0]).parent / "bad.json"; bp.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="after cut-off"):
        MERGE.main(D, [str(bp), *paths[1:]])
    with pytest.raises(ValueError, match="Missing required"):
        MERGE.main(D, paths[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        MERGE.main(D, paths + [paths[0]])
