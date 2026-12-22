"""Fixture-HTTP unit tests for live adapters 254-258 (no network, tmp paths only)."""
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
C = load("lmc", "254_live_manifest_common.py")
DC = load("dc", "255_capture_dc_4day_manifest.py")
SAP = load("sap", "256_capture_gas_sap_manifest.py")
IC = load("ic", "257_capture_ic_trades_manifest.py")
SH = load("sh", "258_capture_school_holiday_manifest.py")
def ckan(records): return json.dumps({"success": True, "result": {"records": records}}).encode()
def man(p): return json.loads(Path(p).read_text())

class FakeResp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False

# ---------- common ----------
def test_cutoff_is_london_midnight_across_dst():
    assert C.london_d0_utc("2026-10-25") == pd.Timestamp("2026-10-24T23:00Z")  # BST eve of autumn change
    assert C.london_d0_utc("2026-10-26") == pd.Timestamp("2026-10-26T00:00Z")
    assert C.london_d0_utc("2026-03-29") == pd.Timestamp("2026-03-29T00:00Z")  # GMT eve of spring change
    assert C.london_d0_utc("2026-03-30") == pd.Timestamp("2026-03-29T23:00Z")

def test_write_manifest_rejects_at_or_after_cutoff_and_overwrite(tmp_path):
    c = C.london_d0_utc("2026-10-25")
    with pytest.raises(ValueError, match="availability"):
        C.write_manifest("2026-10-25", "x", b"r", {"a": 1}, c, c - pd.Timedelta(minutes=1), out_root=tmp_path)
    with pytest.raises(ValueError, match="Capture"):
        C.write_manifest("2026-10-25", "x", b"r", {"a": 1}, c - pd.Timedelta(hours=1), c, out_root=tmp_path)
    with pytest.raises(ValueError, match="later than the capture"):
        C.write_manifest("2026-10-25", "x", b"r", {"a": 1}, c - pd.Timedelta(minutes=1), c - pd.Timedelta(hours=1), out_root=tmp_path)
    p = C.write_manifest("2026-10-25", "x", b"raw", {"a": 1}, c - pd.Timedelta(hours=2), c - pd.Timedelta(hours=1), out_root=tmp_path)
    m = man(p); s = m["sources"][0]
    assert set(m) == {"delivery_date", "cutoff_utc", "captured_at_utc", "sources"}
    assert s["raw_sha256"] == hashlib.sha256((p.parent / s["raw_file"]).read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        C.write_manifest("2026-10-25", "x", b"raw", {"a": 1}, c - pd.Timedelta(hours=2), c - pd.Timedelta(hours=1), out_root=tmp_path)

def test_live_guard_refuses_at_cutoff():
    c = C.london_d0_utc("2026-10-25")
    assert C.guard_live_window("2026-10-25", now=c - pd.Timedelta(seconds=1)) == c
    with pytest.raises(ValueError, match="before London D0"):
        C.guard_live_window("2026-10-25", now=c)

def test_http_get_uses_mocked_urlopen(monkeypatch):
    seen = []
    body = b'{"result": {"records": [{"x": 1}]}}'
    monkeypatch.setattr(C.urllib.request, "urlopen", lambda req, timeout: seen.append(req.full_url) or FakeResp(body))
    assert DC.fetch() == body and "resource_id=d5c3b48a" in seen[0]
    SAP.fetch("2026-10-25"); assert "latestFlag=N" in seen[1] and "PUBOB603" in seen[1]


def test_dc_fetch_falls_back_to_history_csv_when_datastore_is_empty(monkeypatch):
    csv = b"Forecast_Created,Forecast_Target_Date,Service_Type,EFA_1\r\n19/10/2026,20/10/2026,DC-H,1495\r\n"
    meta = json.dumps({"result": {"resources": [{"id": "d5c3b48a-a0a9-4d57-a02a-ac0af09a6298", "url": "https://example.test/history.csv"}]}}).encode()
    responses = {"datastore_search": b'{"result": {"records": []}}', "package_show": meta, "history.csv": csv}
    def fake(req, timeout):
        return FakeResp(next(v for k, v in responses.items() if k in req.full_url))
    monkeypatch.setattr(C.urllib.request, "urlopen", fake)
    assert DC.fetch() == csv


def test_dc_select_reads_history_csv_with_mixed_date_formats():
    efa = ",".join(str(100 + i) for i in range(1, 7))
    rows = ["Forecast_Created,Forecast_Target_Date,Service_Type,EFA_1,EFA_2,EFA_3,EFA_4,EFA_5,EFA_6"]
    for created in ("18/10/2026", "2026-10-19"):  # older rows DD/MM/YYYY, recent rows ISO
        for svc in ("DC-H", "DC-L"):
            rows.append(f"{created},20/10/2026,{svc},{efa}")
    vals, _rule_avail, rows_out = DC.select("\r\n".join(rows).encode(), "2026-10-20")
    assert set(vals) == set(DC.FEATURES) and len(rows_out) == 2

# ---------- DC ----------
def dc_rec(created, target, svc, base):
    return {"Forecast_Created": created, "Forecast_Target_Date": target, "Service_Type": svc, **{f"EFA_{i}": base + i for i in range(1, 7)}}

def test_dc_latest_created_on_or_before_dm1_and_late_rejected(tmp_path):
    raw = ckan([dc_rec("2026-10-22", "2026-10-25", "DC-H", 100), dc_rec("2026-10-22", "2026-10-25", "DC-L", 200),
                dc_rec("2026-10-24", "2026-10-25", "DC-H", 300), dc_rec("2026-10-24", "2026-10-25", "DC-L", 400),
                dc_rec("2026-10-25", "2026-10-25", "DC-H", 900), dc_rec("2026-10-25", "2026-10-25", "DC-L", 900)])
    cap = pd.Timestamp("2026-10-24T21:00Z")
    p = DC.capture("2026-10-25", raw, cap, tmp_path); s = man(p)["sources"][0]
    assert s["values"]["dc_dch_efa_sum"] == sum(300 + i for i in range(1, 7))  # created D-1, not same-day 900
    assert s["values"]["dc_dcl_efa_max"] == 406
    assert s["source_available_at_utc"] == cap.isoformat()
    assert s["rule_available_at_utc"] == "2026-10-24T22:59:59+00:00"  # end of London D-1 in BST

def test_dc_only_same_day_forecast_is_rejected():
    raw = ckan([dc_rec("2026-10-25", "2026-10-25", "DC-H", 1), dc_rec("2026-10-25", "2026-10-25", "DC-L", 1)])
    with pytest.raises(ValueError, match="No complete admissible DC"):
        DC.select(raw, "2026-10-25")

def test_dc_missing_service_rejected():
    with pytest.raises(ValueError, match="dc_dcl"):
        DC.select(ckan([dc_rec("2026-10-24", "2026-10-25", "DC-H", 1)]), "2026-10-25")

# ---------- SAP ----------
def sap_csv(rows):
    head = "Applicable At,Applicable For,Data Item,Value,Generated Time,Quality Indicator\n"
    return (head + "".join(f"{a},{g},SAP,{v},x,A\n" for a, g, v in rows)).encode("utf-8-sig")

def test_sap_first_published_only_and_late_day_excluded(tmp_path):
    raw = sap_csv([("23/10/2026 12:40:00", "22/10/2026", 3.00), ("24/10/2026 09:00:00", "22/10/2026", 3.50),  # revision ignored
                   ("24/10/2026 12:41:00", "23/10/2026", 4.00), ("24/10/2026 18:00:00", "23/10/2026", 4.40),
                   ("25/10/2026 12:40:00", "24/10/2026", 5.00)])  # D-1 gas day first published after D0
    p = SAP.capture("2026-10-25", raw, pd.Timestamp("2026-10-24T22:00Z"), tmp_path); s = man(p)["sources"][0]
    assert s["values"]["sap_latest_p_kwh"] == 4.00
    assert s["sap_gas_day"] == "2026-10-23"
    assert s["source_available_at_utc"] == "2026-10-24T11:41:00+00:00"  # 12:41 BST
    assert s["excluded_late_first_publications"] == ["2026-10-24"]

def test_sap_first_publication_exactly_at_cutoff_rejected():
    # D=2026-03-30: London D0 = 2026-03-29T23:00Z = 00:00 BST on 30/03
    raw = sap_csv([("30/03/2026 00:00:00", "28/03/2026", 9.0), ("27/03/2026 12:40:00", "26/03/2026", 2.0)])
    vals, _avail, ev = SAP.select(raw, "2026-03-30")
    assert vals["sap_latest_p_kwh"] == 2.0 and ev["excluded_late_first_publications"] == ["2026-03-28"]

def test_sap_ambiguous_autumn_hour_takes_later_instant():
    # 01:30 on 25/10/2026 occurs twice; later reading is 01:30 GMT = 01:30Z
    raw = sap_csv([("25/10/2026 01:30:00", "24/10/2026", 7.0)])
    _, avail, _ = SAP.select(raw, "2026-10-26")
    assert avail == pd.Timestamp("2026-10-25T01:30Z")

def test_sap_nothing_admissible():
    with pytest.raises(ValueError, match="No first-published"):
        SAP.select(sap_csv([("25/10/2026 12:40:00", "24/10/2026", 5.0)]), "2026-10-25")

# ---------- IC trades ----------
def trade(pub, start, bs, vol): return {"Published DateTime": pub, "Start Time": start, "Buy Sell": bs, "Volume Required": vol}

def test_ic_naive_published_uses_later_reading_in_bst():
    # D=2026-10-25, cut-off 2026-10-24T23:00Z (still BST on D-1); offline replay of a late-fetched payload
    raw = ckan([trade("2026-10-24T22:30:00", "2026-10-24T12:00:00", "Buy", 100),   # UTC read 22:30Z < 23:00Z -> admit
                trade("2026-10-24T23:30:00", "2026-10-24T13:00:00", "Sell", 50),   # UTC read 23:30Z >= cut-off -> reject (London read 22:30Z would admit)
                trade("2026-10-24T23:00:00+00:00", "2026-10-24T14:00:00", "Sell", 70),  # explicit, equal to cut-off -> reject
                trade("2026-10-24T10:00:00", "2026-10-25T12:00:00", "Buy", 999)])  # delivers on D, not D-1
    vals, avail, ev = IC.select(raw, "2026-10-25")
    assert vals == {"ic_trades_dm1_count": 1.0, "ic_trades_dm1_buy_mw": 100.0, "ic_trades_dm1_sell_mw": 0.0}
    assert ev["excluded_published_at_or_after_cutoff"] == 2 and avail == pd.Timestamp("2026-10-24T22:30Z")

def test_ic_live_capture_writes_manifest(tmp_path):
    raw = ckan([trade("2026-10-24T22:30:00", "2026-10-24T12:00:00", "Buy", 100)])
    p = IC.capture("2026-10-25", raw, pd.Timestamp("2026-10-24T22:45Z"), tmp_path); s = man(p)["sources"][0]
    assert s["source_available_at_utc"] == "2026-10-24T22:30:00+00:00" and s["values"]["ic_trades_dm1_count"] == 1.0
    with pytest.raises(FileExistsError):
        IC.capture("2026-10-25", raw, pd.Timestamp("2026-10-24T22:45Z"), tmp_path)

def test_ic_live_capture_at_cutoff_refused(tmp_path):
    raw = ckan([trade("2026-10-24T20:00:00", "2026-10-24T12:00:00", "Buy", 1)])
    with pytest.raises(ValueError, match="Capture is at or after"):
        IC.capture("2026-10-25", raw, pd.Timestamp("2026-10-24T23:00Z"), tmp_path)

def test_ic_gmt_spring_boundary():
    # D=2026-03-29: cut-off 2026-03-29T00:00Z (GMT); D=2026-03-30 cut-off 2026-03-29T23:00Z
    raw = ckan([trade("2026-03-28T23:59:00", "2026-03-28T12:00:00", "Buy", 10),
                trade("2026-03-29T00:00:00Z", "2026-03-28T13:00:00", "Buy", 20)])
    vals, avail, _ = IC.select(raw, "2026-03-29")  # replay: 00:00Z row exists only in a post-cut-off fetch
    assert vals["ic_trades_dm1_count"] == 1 and avail == pd.Timestamp("2026-03-28T23:59Z")
    raw2 = ckan([trade("2026-03-29T23:30:00", "2026-03-29T12:00:00", "Sell", 5)])
    vals2, avail2, _ = IC.select(raw2, "2026-03-30", "2026-03-29T23:59:00Z")
    assert vals2["ic_trades_dm1_count"] == 0 and avail2 == pd.Timestamp("2026-03-29T23:59Z")

def test_ic_published_after_capture_flags_timezone_contradiction():
    raw = ckan([trade("2026-10-24T21:30:00", "2026-10-24T12:00:00", "Buy", 1)])
    with pytest.raises(ValueError, match="timezone assumption"):
        IC.select(raw, "2026-10-25", "2026-10-24T21:00Z")

def test_ic_empty_payload_rejected():
    with pytest.raises(ValueError, match="Empty"):
        IC.select(ckan([]), "2026-10-25", "2026-10-24T21:00Z")

# ---------- school holidays ----------
def sh_raw():
    return ckan([{"Date": "2026-10-26", "Local_Authority": "A", "Multiplier": 0.6, "School_Holiday": 1},
                 {"Date": "2026-10-26", "Local_Authority": "B", "Multiplier": 0.4, "School_Holiday": 0},
                 {"Date": "2026-10-26", "Local_Authority": "B", "Multiplier": 0.4, "School_Holiday": 1},  # duplicate, last kept
                 {"Date": "2026-10-27", "Local_Authority": "A", "Multiplier": 0.6, "School_Holiday": 0}])

def test_school_holiday_deterministic_and_hashed(tmp_path):
    a = SH.capture("2026-10-26", sh_raw(), "2026-10-20T08:00Z", "2026-10-25T20:00Z", tmp_path / "a")
    b = SH.capture("2026-10-26", sh_raw(), "2026-10-20T08:00Z", "2026-10-25T20:00Z", tmp_path / "b")
    sa, sb = man(a)["sources"][0], man(b)["sources"][0]
    assert sa["values"] == sb["values"] == {"school_holiday_share": 1.0}
    assert sa["raw_sha256"] == sb["raw_sha256"] == hashlib.sha256(sh_raw()).hexdigest()
    assert SH.school_year("2026-10-26") == "2026/27" and SH.school_year("2026-08-31") == "2025/26"

def test_school_holiday_rejects_payload_obtained_after_cutoff(tmp_path):
    with pytest.raises(ValueError, match="availability"):
        SH.capture("2026-10-26", sh_raw(), "2026-10-26T00:00Z", "2026-10-25T20:00Z", tmp_path)

def test_school_holiday_missing_date_and_unknown_year():
    with pytest.raises(ValueError, match="not in school-holiday"):
        SH.share(sh_raw(), "2026-10-28")
    with pytest.raises(ValueError, match="No NESO school-holiday resource"):
        SH.fetch("2027-09-10")
