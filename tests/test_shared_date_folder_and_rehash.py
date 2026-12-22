"""Several adapters share one delivery-date folder; 249 re-hashes every raw payload. Fixtures + tmp only."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
def load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "src" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
C, DC, SAP, IC, SH = (load(n, f) for n, f in [("lmc", "254_live_manifest_common.py"), ("dc", "255_capture_dc_4day_manifest.py"),
                       ("sap", "256_capture_gas_sap_manifest.py"), ("ic", "257_capture_ic_trades_manifest.py"), ("sh", "258_capture_school_holiday_manifest.py")])
W, E, MERGE = load("w252", "252_capture_windfor_manifest.py"), load("e248", "248_capture_elexon_clean_context.py"), load("m249", "249_merge_clean_snapshot_evidence.py")
D = "2027-03-28"; CUT = pd.Timestamp("2027-03-28T00:00Z"); CAP = CUT - pd.Timedelta(hours=2)
ckan = lambda r: json.dumps({"result": {"records": r}}).encode()

class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False

def run_all(root, monkeypatch):
    monkeypatch.setattr(W, "OUT", root); monkeypatch.setattr(E, "RAW", root)
    wind = {"data": [{"settlementDate": D, "settlementPeriod": sp, "publishTime": "2027-03-27T09:00:00Z", "generation": 5000 + sp} for sp in range(1, 47)]}
    monkeypatch.setattr(W.urllib.request, "urlopen", lambda url, timeout=60: Resp(json.dumps(wind).encode()))
    W.main(D)
    dg = pd.DataFrame([{"da_solar_mean_mw": 900.0, "da_solar_peak_mw": 3000.0, "da_wind_dgws_mean_mw": 7000.0, "da_wind_dgws_peak_mw": 9000.0, "source_available_at_utc": "2027-03-27T08:00:00+00:00"}])
    nd = pd.DataFrame([{"ndf_mean_mw": 25000.0, "ndf_peak_mw": 31000.0, "ndf_min_mw": 19000.0, "source_available_at_utc": "2027-03-27T08:30:00+00:00"}])
    monkeypatch.setattr(E.DGWS, "fetch_one", lambda d: pd.DataFrame({"x": [1]})); monkeypatch.setattr(E.DGWS, "features", lambda raw: dg)
    monkeypatch.setattr(E.NDF, "fetch_one", lambda d: pd.DataFrame({"y": [2]})); monkeypatch.setattr(E.NDF, "features", lambda raw: nd)
    E.main(D)
    efa = {f"EFA_{i}": 10.0 * i for i in range(1, 7)}
    DC.capture(D, ckan([{"Forecast_Created": "2027-03-27", "Forecast_Target_Date": D, "Service_Type": s, **efa} for s in ("DC-H", "DC-L")]), CAP, root)
    SAP.capture(D, b"Applicable At,Applicable For,Value\n27/03/2027 12:40:00,26/03/2027,3.3\n", CAP, root)
    IC.capture(D, ckan([{"Published DateTime": "2027-03-27T09:00:00", "Start Time": "2027-03-27T12:00:00", "Buy Sell": "Buy", "Volume Required": 150}]), CAP, root)
    SH.capture(D, ckan([{"Date": D, "Local_Authority": "A", "Multiplier": 1.0, "School_Holiday": 0}]), "2027-03-01T09:00Z", CAP, root)
    return sorted(str(p) for p in (root / D).glob("*.manifest.json"))

def test_all_fragments_survive_in_one_date_folder_and_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(MERGE, "OUT", tmp_path / "snap")
    paths = run_all(tmp_path / "payloads", monkeypatch)
    names = {Path(p).name for p in paths}
    assert names == {"windfor.manifest.json", "dgws_ndf.manifest.json", "dc_4day.manifest.json", "gas_sap.manifest.json", "ic_trades.manifest.json", "school_holidays.manifest.json"}
    for p in paths:
        for s in json.loads(Path(p).read_text())["sources"]:
            assert hashlib.sha256((Path(p).parent / s["raw_file"]).read_bytes()).hexdigest() == s["raw_sha256"]
    MERGE.main(D, paths)
    snap = json.loads((tmp_path / "snap" / D / "snapshot.json").read_text())
    assert MERGE.REQUIRED <= set(snap) and len(snap["source_evidence"]) == 7  # dgws + ndf share one manifest
    assert snap["wind_da_earliest_mw"] == pytest.approx(5000 + 23.5) and snap["ndf_min_mw"] == 19000.0
    with pytest.raises(FileExistsError):  # merged snapshot is write-once too
        MERGE.main(D, paths)

def test_second_write_of_same_source_refused(tmp_path, monkeypatch):
    run_all(tmp_path, monkeypatch)
    before = (tmp_path / D / "windfor.raw.json").read_bytes()
    with pytest.raises(FileExistsError): W.main(D)
    with pytest.raises(FileExistsError): E.main(D)
    with pytest.raises(FileExistsError):
        SAP.capture(D, b"Applicable At,Applicable For,Value\n27/03/2027 12:40:00,26/03/2027,9.9\n", CAP, tmp_path)
    assert (tmp_path / D / "windfor.raw.json").read_bytes() == before
    assert json.loads((tmp_path / D / "gas_sap.manifest.json").read_text())["sources"][0]["values"]["sap_latest_p_kwh"] == 3.3

def test_write_new_is_exclusive(tmp_path):
    C.write_new(tmp_path / "a", b"1")
    with pytest.raises(FileExistsError): C.write_new(tmp_path / "a", b"2")
    assert (tmp_path / "a").read_bytes() == b"1"

def test_tampered_raw_payload_refused_by_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(MERGE, "OUT", tmp_path / "snap")
    paths = run_all(tmp_path / "p", monkeypatch)
    raw = tmp_path / "p" / D / "ic_trades.raw"; raw.write_bytes(raw.read_bytes() + b" ")
    with pytest.raises(ValueError, match=r"SHA-256 mismatch.*ic_trades\.raw"):
        MERGE.main(D, paths)
    assert not (tmp_path / "snap" / D / "snapshot.json").exists()

def test_missing_raw_payload_refused_by_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(MERGE, "OUT", tmp_path / "snap")
    paths = run_all(tmp_path / "p", monkeypatch)
    (tmp_path / "p" / D / "ndf.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"ndf\.json"):
        MERGE.main(D, paths)
