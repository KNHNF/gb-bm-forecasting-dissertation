import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "fixture_spike_study", ROOT / "src" / "137_premier_league_fixture_spike_study.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_break_window_marks_half_time_settlement_period():
    fixtures = pd.DataFrame({"kickoff_utc": [pd.Timestamp("2024-08-16T19:00:00Z")]})
    frame = pd.DataFrame({
        "settlement_start_utc": [pd.Timestamp("2024-08-16T19:30:00Z"), pd.Timestamp("2024-08-16T19:45:00Z")],
    })

    marked = module.mark_event_windows(frame, module.scheduled_break_windows(fixtures))

    assert marked["is_fixture_break_window"].tolist() == [False, True]
    assert marked["event_count"].tolist() == [0, 1]


def test_control_matches_the_event_settlement_period_and_weekday():
    frame = pd.DataFrame({
        "settlementDate": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-02"]),
        "settlementPeriod": [40, 40, 40],
        "is_fixture_break_window": [True, False, False],
        "is_rolling_proxy_spike": [True, False, True],
        "approx_cost_gbp": [30.0, 10.0, 100.0],
    })

    table = module.compare_event_and_matched_control(frame).set_index("group")

    assert table.loc["fixture_break_window", "spike_rate"] == 1.0
    assert table.loc["same_period_weekday_control", "spike_rate"] == 0.0
