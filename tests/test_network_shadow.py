import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("network", Path(__file__).resolve().parents[1] / "src/283_network_shadow.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def sample(day):
    return pd.DataFrame([(g, t, 100, -92) for g in m.GROUPS for t in m.slots(day)],
                        columns=["group", "time", "limit", "flow"])


@pytest.mark.parametrize("date,n", [("2026-03-29", 46), ("2026-10-25", 50), ("2026-12-15", 48)])
def test_boundary_grid(date, n):
    day = pd.Timestamp(date)
    data = sample(day)
    assert len(data) == 2*n
    features = m.features(data, day)
    assert len(features) == 10 and features["SCOTEX_peak_ratio"] == .92
    for bad in [data.iloc[1:], pd.concat([data.iloc[1:], data.tail(1)]), data.assign(limit=0), data.assign(flow=np.nan)]:
        with pytest.raises(ValueError):
            m.features(bad, day)


def test_mixed_iso_precision():
    raw = b"Constraint Group,Date_ Time GMT_BST,Limit_MW,Flow_MW\nSCOTEX,2023-10-28T00:00:00,100,10\nFLOWSTH,2023-10-28T00:00,200,20\n"
    assert m.parse(raw).time.tolist() == [pd.Timestamp("2023-10-28")]*2


def test_label_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "HOME", tmp_path)
    day = pd.Timestamp("2026-12-15")
    m.save(tmp_path / "forecast_2026-12-15.json", {"delivery_date": "2026-12-15", "issued_utc": "2026-12-14T23:55Z", "inputs": {"x": 1}})
    train = pd.DataFrame({"date": [m.END], "x": [0], m.TARGET: [5]})
    feed = pd.DataFrame({"SETT_DATE": day, "SETT_PERIOD": range(1,49), "neso_total": 1.0})
    assert len(m.extend(train, day+14*m.DAY, feed)) == 1
    assert len(m.extend(train, day+15*m.DAY, feed)) == 2
    feed.loc[0, "SETT_PERIOD"] = 2
    assert len(m.extend(train, day+15*m.DAY, feed)) == 1


def test_paired_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "HOME", tmp_path)
    monkeypatch.setattr(m, "RAW", tmp_path)
    monkeypatch.setattr(m, "SHADOW", tmp_path)
    monkeypatch.setattr(m, "SEED", tmp_path/"seed.csv")
    day = pd.Timestamp("2030-12-15")
    date = str(day.date())
    now = m.midnight(day)-pd.Timedelta(minutes=5)
    record = {"delivery_date": date, "received_utc": "2030-12-14T16:00Z", "records": json.loads(sample(day).to_json(orient="records",date_format="iso"))}
    m.save(tmp_path/"network_2030-12-15_160000.json", record)
    inputs = dict.fromkeys(m.FEATURES, 1.0)
    folder = tmp_path/"prospective_clean_snapshots"/date
    folder.mkdir(parents=True)
    snap = folder/"snapshot.json"
    m.save(snap, dict(inputs, delivery_date=date, cutoff_utc=m.midnight(day).isoformat(), captured_at_utc="2030-12-14T23:49Z"))
    feed = tmp_path/"prospective_clean_source_payloads"/date/"baseline_inputs"
    feed.mkdir(parents=True)
    (feed/"neso_daily_cost_feed.csv").touch()
    m.save(tmp_path/"shadow_2030-12-15.json", {"delivery_date": date, "snapshot_sha256": m.digest(snap.read_bytes()), "created_at_utc": "2030-12-14T23:52Z", "feed_sha256": m.digest(b"")})
    m.SEED.touch()
    extra = list(m.features(sample(day), day))
    train = pd.DataFrame(np.random.default_rng(44).normal(size=(400, len(m.FEATURES+extra)+1)), columns=m.FEATURES+extra+[m.TARGET])
    train["date"] = pd.date_range(end=m.END, periods=400)
    monkeypatch.setattr(m, "development", lambda: (train, extra))
    with pytest.raises(ValueError):
        m.inputs(day, m.midnight(day))
    with pytest.raises(ValueError):
        m.inputs(day, now-m.DAY)
    m.forecast(day, now)
    out = tmp_path/"forecast_2030-12-15.json"
    before = out.read_bytes()
    assert set(json.loads(before)["forecasts"]) == {"control", "network"}
    m.forecast(day, now)
    assert out.read_bytes() == before
    with pytest.raises(FileExistsError):
        m.save(out, {})
