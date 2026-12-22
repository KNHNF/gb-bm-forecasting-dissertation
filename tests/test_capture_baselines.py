"""Live baseline capture: arms computed from synthetic inputs, fallback to B1 when an input is missing, refusal at or after the cut-off."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b271", ROOT / "src" / "271_capture_baselines_and_provenance.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
D = "2027-03-28"; BEFORE = "2027-03-27T20:00Z"


def history():
    rng = np.random.default_rng(1); dates = pd.date_range("2025-01-01", periods=600)
    h = pd.DataFrame({k: rng.normal(size=len(dates)) for k in M.PHYS}); h["date"] = dates; h["day_of_week"] = dates.dayofweek
    h[M.TARGET] = 3e6 + 1e5 * h["ndf_mean_mw"] + rng.normal(scale=1e4, size=len(dates)); return h


def neso(days=10):
    rows = [{"SETT_DATE": str(d.date()), "SETT_PERIOD": sp, "neso_total": 1000.0 * (i + 1)} for i, d in enumerate(pd.date_range("2027-03-10", periods=days)) for sp in range(1, 49)]
    return pd.DataFrame(rows)


@pytest.fixture
def env(tmp_path, monkeypatch):
    for attr, sub in [("RAW", "raw"), ("SNAP", "snap"), ("RESULTS", "res"), ("PROC", "proc"), ("EXT", "ext")]:
        (tmp_path / sub).mkdir(); monkeypatch.setattr(M, attr, tmp_path / sub)
    h = history(); h.to_parquet(tmp_path / "proc" / "clean_daily_development_features.parquet")
    pairs = pd.DataFrame({"delivery_date": h.date, "d3_elexon_bm_cost_gbp": h[M.TARGET] * 0.8 + 1e4})
    pairs.to_parquet(tmp_path / "ext" / "elexon_bm_cost.parquet")
    (tmp_path / "snap" / D).mkdir(); (tmp_path / "snap" / D / "snapshot.json").write_text(json.dumps({k: 0.5 for k in M.PHYS}))
    monkeypatch.setattr(M, "fetch_neso", lambda: neso())
    monkeypatch.setattr(M, "fetch_proxy", lambda day: {"settlement_date": str(day.date()), "ebocf_offer_gbp": 3e6, "ebocf_bid_gbp": -5e5, "ebocf_offer_sp": 48, "ebocf_bid_sp": 48,
                                                       "disbsad_cost_gbp": 1e5, "ebocf_max_created_utc": "2027-03-26T12:00:00Z"})
    return tmp_path


def test_all_arms_computed_and_saved(env):
    M.main(D, now=BEFORE)
    r = json.loads((env / "res" / f"271_prospective_baselines_{D}.json").read_text())
    assert all(not r["arms"][a]["fallback"] for a in M.ARMS) and not r["errors"]
    assert r["arms"]["B2"]["value"] == pytest.approx(np.mean([1000.0 * 48 * (i + 1) for i in range(3, 10)]))
    assert r["arms"]["B6"]["value"] == pytest.approx(0.5 * (r["arms"]["B1"]["value"] + r["arms"]["B4"]["value"]))
    assert pd.Timestamp(r["created_at_utc"]) < pd.Timestamp(r["cutoff_utc"]) and r["provenance"]["pip_freeze_sha256"]
    assert (env / "raw" / D / "baseline_inputs" / "elexon_proxy_d3.json").exists()


def test_missing_proxy_falls_back_to_b1_for_b4_family(env, monkeypatch):
    def broken(day): raise RuntimeError("endpoint down")
    monkeypatch.setattr(M, "fetch_proxy", broken)
    M.main(D, now=BEFORE)
    r = json.loads((env / "res" / f"271_prospective_baselines_{D}.json").read_text())
    for a in ("B4", "B4c", "B6"):
        assert r["arms"][a]["fallback"] and r["arms"][a]["value"] == r["arms"]["B1"]["value"]
    assert not r["arms"]["B1"]["fallback"] and "B4" in r["errors"]


def test_refuses_at_or_after_cutoff_and_overwrite(env):
    with pytest.raises(ValueError, match="before London D0"):
        M.main(D, now="2027-03-28T00:05Z")
    M.main(D, now=BEFORE)
    with pytest.raises(FileExistsError):
        M.main(D, now=BEFORE)
