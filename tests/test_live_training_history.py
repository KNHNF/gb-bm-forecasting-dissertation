import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("m280", Path(__file__).parent.parent / "src" / "280_live_training_history.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

FEATS, TGT = ["f1", "f2"], "neso_daily_cost_gbp"


def snapshots(folder, days, **change):
    for d in days:
        (folder / str(d.date())).mkdir()
        cutoff = m.cutoff_utc(d)
        x = {"f1": 3.0, "f2": 4.0, "delivery_date": str(d.date()), "cutoff_utc": cutoff.isoformat(),
             "captured_at_utc": (cutoff - pd.Timedelta(minutes=10)).isoformat(), **change}
        (folder / str(d.date()) / "snapshot.json").write_text(json.dumps(x))


def poll(dates):
    rows = [{"SETT_DATE": d, "SETT_PERIOD": p, **{c: 1.0 for c in m.COMPONENTS}} for d in dates for p in range(1, 49)]
    return pd.DataFrame(rows)


def test_stale_record_is_flagged():
    stale = {"delivery_date": "2026-11-27", "training_label_end": "2026-10-06", "label_embargo_days": 15}
    assert "older than the protocol allows" in m.check_training_window(stale)


def test_fresh_record_passes_and_embargo_breach_is_flagged():
    assert m.check_training_window({"delivery_date": "2026-11-27", "training_label_end": "2026-11-12"}) is None
    assert "inside the embargo" in m.check_training_window({"delivery_date": "2026-11-27", "training_label_end": "2026-11-20"})


def test_history_extends_past_dev_table_and_respects_embargo(tmp_path):
    dev = pd.DataFrame({"date": pd.date_range("2026-09-01", "2026-10-06"), "f1": 1.0, "f2": 2.0, TGT: 5.0})
    days = pd.date_range("2026-10-07", "2026-11-26")
    snapshots(tmp_path, days)
    h = m.build_history(dev, tmp_path, poll(days), pd.Timestamp("2026-11-27"), FEATS, TGT)
    assert h.date.max() == pd.Timestamp("2026-11-12")
    assert h[TGT].iloc[-1] == 6.0 * 48


def one_day(ids):
    return pd.DataFrame({"SETT_DATE": "2026-11-08", "SETT_PERIOD": list(ids), **{c: 1.0 for c in m.COMPONENTS}})


def test_labels_need_exact_periods_and_every_component():
    after = pd.Timestamp("2026-11-27")
    assert m.daily_labels(one_day(range(1, 49)), after)[TGT].tolist() == [288.0]
    broken = one_day(range(1, 49))
    broken.loc[0, "Constraints"] = float("nan")
    for bad in (one_day(range(1, 47)), one_day([*range(1, 49), 48]), one_day([*range(1, 48), 49]), broken):
        assert m.daily_labels(bad, after).empty


def test_development_rows_after_the_embargo_are_removed(tmp_path):
    dev = pd.DataFrame({"date": pd.date_range("2026-09-01", "2026-10-06"), "f1": 1.0, "f2": 2.0, TGT: 5.0})
    h = m.build_history(dev, tmp_path, poll(dev.date), pd.Timestamp("2026-10-01"), FEATS, TGT)
    assert h.date.max() == pd.Timestamp("2026-09-16")


@pytest.mark.parametrize("change", [
    {"captured_at_utc": "2026-10-07T23:00:00+00:00"},
    {"cutoff_utc": "2026-10-08T06:00:00+00:00"},
    {"captured_at_utc": "2026-10-07T22:50:00"},
    {"delivery_date": "2026-10-09"},
])
def test_inadmissible_snapshot_is_refused(tmp_path, change):
    dev = pd.DataFrame({"date": pd.date_range("2026-09-01", "2026-10-07"), "f1": 1.0, "f2": 2.0, TGT: 5.0})
    day = pd.Timestamp("2026-10-08")
    snapshots(tmp_path, [day], **change)
    with pytest.raises(ValueError, match="2026-10-08"):
        m.build_history(dev, tmp_path, poll([day]), pd.Timestamp("2026-11-27"), FEATS, TGT)


def test_poll_must_start_well_before_the_cut_off(tmp_path):
    delivery = pd.Timestamp("2026-10-21")
    for name in ("20261020T111005Z", "20261020T225950Z", "20261021T134851Z"):
        (tmp_path / f"poll_{name}.parquet").touch()
    assert m.select_poll(tmp_path, delivery).name == "poll_20261020T111005Z.parquet"
    with pytest.raises(ValueError, match="No poll"):
        m.select_poll(tmp_path, pd.Timestamp("2026-10-20"))


def test_record_cannot_choose_its_own_embargo():
    record = {"delivery_date": "2026-11-27", "training_label_end": "2026-11-26", "label_embargo_days": 1}
    assert "inside the embargo" in m.check_training_window(record)
    assert "differs from the fixed 15" in m.check_training_window({**record, "training_label_end": "2026-11-12"})


def test_missing_label_date_is_a_problem():
    assert "missing" in m.check_training_window({"delivery_date": "2026-11-27", "training_label_end": None})


def test_staleness_uses_the_latest_available_label():
    record = {"delivery_date": "2026-11-27", "training_label_end": "2026-11-06"}
    assert "6 days older than the protocol allows" in m.check_training_window(record)
    assert m.check_training_window(record, latest_available="2026-11-06") is None
    assert "after the latest available" in m.check_training_window(record, latest_available="2026-11-05")
    assert "older than the latest available" in m.check_training_window({**record, "training_label_end": "2026-10-06"}, latest_available="2026-11-06")


def test_poll_without_new_labels_is_refused(tmp_path):
    dev = pd.DataFrame({"date": pd.date_range("2026-09-01", "2026-10-06"), "f1": 1.0, "f2": 2.0, TGT: 5.0})
    snapshots(tmp_path, pd.date_range("2026-10-07", "2026-11-26"))
    with pytest.raises(ValueError, match="missing year"):
        m.build_history(dev, tmp_path, poll(pd.date_range("2026-03-01", "2026-03-31")), pd.Timestamp("2026-11-27"), FEATS, TGT)


def test_skipped_snapshot_is_reported(tmp_path, capsys):
    dev = pd.DataFrame({"date": pd.date_range("2026-09-01", "2026-10-06"), "f1": 1.0, "f2": 2.0, TGT: 5.0})
    days = pd.date_range("2026-10-07", "2026-11-12")
    snapshots(tmp_path, days.drop("2026-10-20"))
    m.build_history(dev, tmp_path, poll(days), pd.Timestamp("2026-11-27"), FEATS, TGT)
    assert "without a snapshot: 2026-10-20" in capsys.readouterr().out
