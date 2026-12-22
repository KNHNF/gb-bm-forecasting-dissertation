import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "spike_failure_atlas", ROOT / "src" / "135_neso_daily_spike_failure_atlas.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_calendar_flags_mark_known_gb_special_days():
    flags = module.calendar_flags(pd.Series([
        pd.Timestamp("2025-04-18"),
        pd.Timestamp("2025-04-21"),
        pd.Timestamp("2025-03-30"),
        pd.Timestamp("2025-12-25"),
    ]))

    assert flags["is_bank_holiday"].tolist() == [True, True, False, True]
    assert flags["is_easter_holiday"].tolist() == [True, True, False, False]
    assert flags["is_dst_transition"].tolist() == [False, False, True, False]
    assert flags["is_christmas_window"].tolist() == [False, False, False, True]


def test_condition_table_counts_detected_spikes():
    frame = pd.DataFrame({
        "is_bank_holiday": [True, True, False],
        "is_christmas_window": [False, False, False],
        "is_easter_holiday": [False, False, False],
        "is_dst_transition": [False, False, False],
        "is_weekend": [True, False, False],
        "is_winter": [True, True, True],
        "actual_spike": [True, True, False],
        "risk_alert_at_50pct": [True, False, False],
        "risk_probability_xgb": [0.9, 0.2, 0.1],
        "absolute_point_error_gbp": [3.0, 2.0, 1.0],
    })

    table = module.condition_table(frame).set_index("condition")

    assert table.loc["bank_holiday", "actual_spike_days"] == 2
    assert table.loc["bank_holiday", "spikes_detected"] == 1
    assert table.loc["bank_holiday", "conditional_recall"] == 0.5
