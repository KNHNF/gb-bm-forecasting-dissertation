import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("spike_risk", ROOT / "src" / "28_neso_daily_spike_risk.py")
spike_risk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(spike_risk)


def test_score_alerts_reports_known_confusion_matrix():
    actual = np.array([True, True, False, False])
    alert = np.array([True, False, True, False])

    result = spike_risk.score_alerts(actual, alert, "test")

    assert result["true_positive_days"] == 1
    assert result["false_positive_days"] == 1
    assert result["false_negative_days"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["false_alarm_rate"] == 0.5
