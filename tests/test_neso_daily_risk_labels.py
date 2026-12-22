import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("risk_labels", ROOT / "src" / "30_neso_daily_risk_labels.py")
risk_labels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(risk_labels)


def test_labels_use_only_prior_costs(monkeypatch):
    monkeypatch.setattr(risk_labels, "CALIBRATION_ROWS", 3)
    frame = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=5),
        "neso_daily_cost_gbp": [10.0, 20.0, 30.0, 1_000.0, 40.0],
    })

    result = risk_labels.add_risk_labels(frame)

    assert result.loc[3, "risk_threshold_p90_gbp"] == 28.0
    assert bool(result.loc[3, "spike_top10pct"])
    assert result.loc[4, "risk_threshold_p90_gbp"] == 806.0
