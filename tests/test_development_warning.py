import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "warning", Path(__file__).parents[1] / "src/293_development_warning.py"
)
warning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(warning)


def sample():
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=150),
        "actual_gbp": [10.0] * 150,
        "nested": [11.0] * 150,
    })


def test_future_costs_cannot_change_first_decision():
    data = sample()
    original = warning.replay(data).iloc[0]
    data.loc[120:, "actual_gbp"] = 1e9
    changed = warning.replay(data).iloc[0]
    assert original.last_label == data.date[119]
    assert original.date == data.date[134]
    assert original.threshold_gbp == changed.threshold_gbp == 10
    assert original.warning and changed.warning
    assert not original.event and changed.event


def test_irregular_dates_and_strict_threshold():
    data = sample().drop(index=125)
    data["nested"] = 10
    out = warning.replay(data)
    assert out.date.iloc[0] == data.date[134]
    assert not out.warning.any()
    assert warning.metrics(out.event, out.warning)["precision"] is None


def test_reject_outside_development_duplicates_and_missing_values():
    data = sample()
    with pytest.raises(ValueError, match="development dates"):
        warning.replay(data.assign(date=pd.date_range(warning.END, periods=len(data))))
    with pytest.raises(ValueError, match="duplicate"):
        warning.replay(pd.concat([data, data]))
    with pytest.raises(ValueError, match="invalid"):
        warning.replay(data.assign(nested=float("nan")))


def test_known_errors():
    m = warning.metrics(pd.Series([True, True, False, False]), pd.Series([True, False, True, False]))
    assert m == {"hits": 1, "misses": 1, "false_alarms": 1, "correct_negatives": 1,
                 "precision": 0.5, "recall": 0.5}


def test_replay_hides_outcome_until_requested(capsys):
    data = sample()
    day = data.date.iloc[-1]
    warning.show(day, data)
    assert "Observed" not in capsys.readouterr().out
    warning.show(day, data, reveal=True)
    assert "false alarm" in capsys.readouterr().out


def test_needs_120_eligible_costs():
    costs = sample().set_index("date").actual_gbp
    day = costs.index[0] + pd.Timedelta(days=134)
    assert warning.issue(day, 11.0, costs)["last_label"] == day - warning.LAG
    assert warning.issue(day, 11.0, costs.drop(costs.index[0])) is None


def test_missing_lag_day_uses_an_older_label():
    costs = sample().set_index("date").actual_gbp
    day = costs.index[140]
    row = warning.issue(day, 11.0, costs.drop(day - warning.LAG))
    assert row["last_label"] == day - warning.LAG - pd.Timedelta(days=1)


def test_equality_is_neither_warning_nor_event():
    data = sample().assign(nested=10.0)
    out = warning.replay(data)
    assert (out.forecast_gbp == out.threshold_gbp).all() and (out.actual_gbp == out.threshold_gbp).all()
    assert not (out.warning | out.persistence | out.event).any()


def test_costs_after_the_lag_cannot_change_any_decision():
    data = sample().assign(actual_gbp=range(150), nested=120.0)
    decision = ["date", "last_label", "threshold_gbp", "warning", "persistence"]
    day = data.date.iloc[-1]
    changed = data.assign(actual_gbp=data.actual_gbp.where(data.date <= day - warning.LAG, 1e9))
    pd.testing.assert_series_equal(warning.replay(data)[decision].iloc[-1], warning.replay(changed)[decision].iloc[-1])


def test_non_finite_inputs_are_refused():
    data = sample()
    for column in ("actual_gbp", "nested"):
        for value in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="invalid"):
                warning.replay(data.assign(**{column: data[column].where(data.index != 5, value)}))


def test_reveal_does_not_change_the_decision_lines(capsys):
    data = sample()
    warning.show(data.date.iloc[-1], data)
    before = capsys.readouterr().out
    warning.show(data.date.iloc[-1], data, reveal=True)
    assert capsys.readouterr().out.startswith(before)


def test_last_development_day_is_the_boundary():
    costs = pd.Series(10.0, index=pd.date_range(end=warning.END, periods=150))
    assert warning.issue(warning.END, 11.0, costs)["last_label"] == pd.Timestamp("2025-09-12")
    with pytest.raises(ValueError, match="Outside development"):
        warning.issue(warning.END + pd.Timedelta(days=1), 11.0, costs)


def test_locked_replay_reproduces_both_confusion_matrices():
    frame = warning.load_development()
    out = warning.replay(frame)
    counts = {name: list(warning.metrics(out.event, out[name]).values())[:4] for name in ("warning", "persistence")}
    assert (len(frame), len(out), int(out.event.sum())) == (779, 645, 62)
    assert counts == {"warning": [23, 18, 39, 565], "persistence": [8, 44, 54, 539]}
    age = (out.date - out.last_label).dt.days
    assert ((age == 15).sum(), age[age > 15].min(), age.max()) == (610, 16, 32)


def test_changed_input_file_is_refused(tmp_path, monkeypatch):
    source = warning.RESULTS / "265_nested_manifest.json"
    (tmp_path / source.name).write_bytes(source.read_bytes())
    sample().to_parquet(tmp_path / "265_nested_predictions.parquet")
    monkeypatch.setattr(warning, "RESULTS", tmp_path)
    with pytest.raises(ValueError, match="input hash"):
        warning.load_development()
