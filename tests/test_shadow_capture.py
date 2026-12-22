import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("shadow", Path(__file__).resolve().parents[1] / "src/282_shadow_capture.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def feed(day, ids):
    return pd.DataFrame({"SETT_DATE": day, "SETT_PERIOD": list(ids), "neso_total": 1.0})


@pytest.mark.parametrize("date,n", [("2026-03-29", 46), ("2026-10-25", 50), ("2026-11-08", 48)])
def test_exact_london_ids(date, n):
    day = pd.Timestamp(date)
    ids = list(range(1, n+1))
    assert s.periods(day) == n
    assert len(s.eligible_feed(feed(day, ids), day+s.DAY)) == n
    for bad in (ids[:-1], ids[:-1]+[1], ids+[1], ids[:-1]+[n+1], ids[:46] if n > 46 else ids[:-2]):
        assert s.eligible_feed(feed(day, bad), day+s.DAY).empty


def test_new_label_delay_and_embargo(tmp_path, monkeypatch):
    day = pd.Timestamp("2026-12-15")
    now = s.base.cutoff(day) - pd.Timedelta(minutes=6)
    monkeypatch.setattr(s.base, "SNAP", tmp_path)
    dev = pd.DataFrame([{"date": day-17*s.DAY, s.base.TARGET: 1, **dict.fromkeys(s.model.FEATURES, 1)}])
    for lag in (14, 15, 16):
        folder = tmp_path / str((day-lag*s.DAY).date())
        folder.mkdir()
        (folder/"snapshot.json").touch()
    monkeypatch.setattr(s, "evidence", lambda *args: (dict.fromkeys(s.model.FEATURES, 1), {"inputs": {}}))
    for delay in [True, False]:
        data = pd.concat([feed(day-lag*s.DAY, range(1, 49)) for lag in ([14, 16] if delay else [14, 15, 16])])
        history, _, excluded, latest = s.extend(dev, s.eligible_feed(data, day), day, now)
        assert latest == day - (16 if delay else 15)*s.DAY
        assert bool(excluded) == delay
        s.check_fit(history, day, len(history), latest)
        with pytest.raises(ValueError):
            s.check_fit(history, day, len(history), day-17*s.DAY)


def test_capture_rejects_late():
    day = pd.Timestamp("2026-12-15")
    with pytest.raises(ValueError, match="outside"):
        s.capture(day, s.base.cutoff(day))


def test_parallel_fit(tmp_path, monkeypatch):
    day = pd.Timestamp("2030-12-15")
    now = s.base.cutoff(day) - pd.Timedelta(minutes=6)
    dates = pd.date_range(end=day-17*s.DAY, periods=400)
    dev = pd.DataFrame(dict.fromkeys(s.model.FEATURES, 1.0), index=dates)
    dev["date"] = dates
    dev["day_of_week"] = dates.dayofweek
    dev[s.base.TARGET] = range(len(dev))
    for key in ("PROC", "EXT", "SNAP", "RAW"):
        monkeypatch.setattr(s.base, key, tmp_path)
    dev.to_parquet(tmp_path/"clean_daily_development_features.parquet")
    pd.DataFrame({"delivery_date": dates, "d3_elexon_bm_cost_gbp": range(len(dev))}).to_parquet(tmp_path/"elexon_bm_cost.parquet")
    for lag in [0, 15, 16]:
        folder = tmp_path/str((day-lag*s.DAY).date())
        folder.mkdir()
        (folder/"snapshot.json").touch()
    folder = tmp_path/str(day.date())/"baseline_inputs"
    folder.mkdir()
    path = folder/"neso_daily_cost_feed.csv"
    pd.concat([feed(day-lag*s.DAY, range(1, 49)) for lag in range(10, 18)]).to_csv(path, index=False)
    record = {"inputs": {"neso_feed": {"sha256": s.model.sha(path)}}}
    monkeypatch.setattr(s, "evidence", lambda *args: (dict.fromkeys(s.model.FEATURES, 1), record))
    monkeypatch.setattr(s, "proxy", lambda *args: 10.0)
    result = s.capture(day, now)
    assert result["training_rows"] == 402
    assert result["training_label_end"] == result["embargo_limit"] == result["proxy_end"]
    assert not result["baseline_errors"]
    assert len(result["arms"]) == 6
    assert len(result["models"]) == 2


def alert_result(**kw):
    r = {"training_label_end": "2026-11-27", "latest_complete_eligible": "2026-11-30", "proxy_end": "2026-11-27",
         "baseline_errors": [], "arms": {"B1": {"fallback": False}},
         "excluded": {d: "missing snapshot" for d in ("2026-11-28", "2026-11-29", "2026-11-30")}}
    r.update(kw)
    return r


def test_alert_ignores_known_snapshot_gap_only():
    assert not s.needs_alert(alert_result())
    assert s.needs_alert(alert_result(excluded={"2026-11-28": "missing snapshot"}))
    assert s.needs_alert(alert_result(arms={"B1": {"fallback": True}}))
    assert s.needs_alert(alert_result(baseline_errors=["x"]))
    assert s.needs_alert(alert_result(proxy_end="2026-11-26"))
