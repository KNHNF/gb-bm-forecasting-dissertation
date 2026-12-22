import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("risk_evaluation", ROOT / "src" / "32_neso_daily_risk_evaluation.py")
risk_evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(risk_evaluation)


def test_alert_metrics_reports_known_values():
    actual = pd.Series([True, True, False, False])
    alert = pd.Series([True, False, True, False])

    result = risk_evaluation.alert_metrics(actual, alert, "test")

    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["false_alarm_rate"] == 0.5
