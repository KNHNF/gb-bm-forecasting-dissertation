import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("risk_dashboard", ROOT / "src" / "45_risk_dashboard.py")
risk_dashboard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(risk_dashboard)


def test_historical_var_expected_shortfall_uses_upper_tail():
    changes = pd.Series([1.0, 2.0, 3.0, 4.0])

    metrics = risk_dashboard.historical_var_expected_shortfall(changes)

    assert metrics[0]["confidence_pct"] == 95
    assert metrics[0]["historical_var_gbp"] == pytest.approx(3.85)
    assert metrics[0]["expected_shortfall_gbp"] == 4.0
    assert metrics[1]["confidence_pct"] == 99
    assert metrics[1]["historical_var_gbp"] == pytest.approx(3.97)
    assert metrics[1]["expected_shortfall_gbp"] == 4.0


def test_stress_scenario_uses_largest_observed_cost_increase():
    daily = pd.DataFrame({
        "settlementDate": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        "daily_cost_gbp": [100.0, 120.0, 150.0],
        "daily_cost_change_gbp": [10.0, 20.0, 30.0],
    })

    stress = risk_dashboard.build_stress_scenario(daily)

    assert stress["worst_historical_date"] == "2026-01-03"
    assert stress["historical_cost_increase_gbp"] == 30.0
    assert stress["assumed_current_daily_exposure_gbp"] == 150.0
    assert stress["stressed_daily_cost_gbp"] == 180.0
