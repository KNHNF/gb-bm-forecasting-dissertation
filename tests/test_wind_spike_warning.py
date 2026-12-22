import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "wind_spike_warning", ROOT / "src" / "130_wind_spike_warning_h48.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_choose_alerts_marks_two_highest_risks_per_date():
    frame = pd.DataFrame({
        "settlementDate": ["2026-01-01"] * 3 + ["2026-01-02"] * 3,
        "risk_probability": [0.1, 0.9, 0.4, 0.5, 0.2, 0.8],
    })
    alerts = module.choose_alerts(frame)
    assert alerts.tolist() == [False, True, True, True, False, True]


def test_evaluate_compares_against_simple_baselines():
    frame = pd.DataFrame({
        "settlementDate": ["2026-01-01"] * 2,
        "actual_spike": [1, 0],
        "risk_probability": [0.9, 0.1],
        "seasonal_probability": [0.2, 0.2],
        "lag48_cost_score": [10.0, 5.0],
    })
    metrics, labelled = module.evaluate(frame)
    assert metrics.loc[0, "alerts"] == 2
    assert "average_precision_seasonal" in metrics.columns
    assert labelled["alert"].all()


def test_warning_configuration_is_fixed():
    assert module.ALERTS_PER_DAY == 2
    assert module.RISK_QUANTILE == 0.95
