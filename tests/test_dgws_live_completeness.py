"""DGWS live adapter: adjacent-day edge rows, full days and the unchanged 40-period rule. Fixtures only, no network."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
def load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "src" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
CAP = load("cap248", "248_capture_elexon_clean_context.py"); DG = CAP.DGWS

def rows(day, periods, publish):
    d = pd.Timestamp(day); out = []
    for sp in periods:
        for psr, q in [("Solar", 100.0), ("Wind Onshore", 2000.0), ("Wind Offshore", 3000.0)]:
            out.append({"publishTime": publish, "processType": "Day Ahead", "psrType": psr, "settlementDate": str(d.date()),
                        "settlementPeriod": sp, "startTime": "x", "quantity": q})
    return pd.DataFrame(out)

PUB = "2026-10-16T16:45:03Z"
def test_full_46_period_day_with_adjacent_edge_rows_passes():
    raw = pd.concat([rows("2026-10-17", range(3, 49), PUB), rows("2026-10-18", [1, 2], PUB), rows("2026-10-16", [47, 48], "2026-10-15T16:45:03Z")])
    f = DG.features(raw.assign(_fetch_day="2026-10-17"))
    assert len(f) == 1 and f.iloc[0]["da_n_sp"] == 46 and f.iloc[0]["da_wind_dgws_mean_mw"] == 5000.0

def test_full_48_period_day_passes():
    f = DG.features(rows("2026-10-17", range(1, 49), PUB).assign(_fetch_day="2026-10-17"))
    assert f.iloc[0]["da_n_sp"] == 48 and not f.iloc[0].filter(like="_mw").isna().any()

def test_partial_response_is_still_rejected(tmp_path, monkeypatch):
    raw = pd.concat([rows("2026-10-17", [47, 48], "2026-10-16T16:45:03Z"), rows("2026-10-18", [1, 2], "2026-10-16T16:45:03Z")])
    f = DG.features(raw.assign(_fetch_day="2026-10-18"))
    assert f.iloc[0]["da_n_sp"] == 2 and f.iloc[0].filter(like="_mw").isna().all()
    monkeypatch.setattr(CAP, "RAW", tmp_path); monkeypatch.setattr(DG, "fetch_one", lambda d: raw)
    monkeypatch.setattr(CAP.pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-10-17T15:00Z")))
    with pytest.raises(ValueError, match="periods=2"):
        CAP.main("2026-10-18")
    assert list(tmp_path.iterdir()) == []

def test_row_published_at_or_after_cutoff_is_excluded():
    late = rows("2026-10-17", range(3, 49), "2026-10-16T23:00:00Z")  # exactly London D0 for 17 Oct (BST)
    f = DG.features(late.assign(_fetch_day="2026-10-17"))
    assert f.empty or f.iloc[0]["da_n_sp"] < 40 or f.iloc[0].filter(like="_mw").isna().all()

@pytest.mark.parametrize("day,cut", [("2026-03-28", "2026-03-28T00:00:00+00:00"), ("2026-03-29", "2026-03-29T00:00:00+00:00"),
                                      ("2026-03-30", "2026-03-29T23:00:00+00:00"), ("2026-10-25", "2026-10-24T23:00:00+00:00"),
                                      ("2026-10-26", "2026-10-26T00:00:00+00:00")])
def test_london_d0_cutoff_is_dst_safe(day, cut):
    assert DG.delivery_cutoff_utc([pd.Timestamp(day)]).iloc[0].isoformat() == cut

def test_row_one_second_before_cutoff_is_kept_on_dst_change_day():
    d = "2026-10-25"  # 25-hour day: D0 is 23:00Z on the 24th
    f = DG.features(rows(d, range(1, 51), "2026-10-24T22:59:59Z").assign(_fetch_day=d))
    assert f.iloc[0]["da_n_sp"] == 50 and not f.iloc[0].filter(like="_mw").isna().any()
