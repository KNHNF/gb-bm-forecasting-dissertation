import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "wind_demand_sensitivity", ROOT / "src" / "127_ex_ante_wind_demand_h48_sensitivity.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_score_reports_all_experiment_arms():
    rows = []
    for date in pd.date_range("2026-01-01", periods=2, freq="D"):
        for period in (1, 2):
            for model, prediction in {
                "baseline": 10.0,
                "demand": 9.0,
                "wind": 11.0,
                "demand_wind": 10.5,
            }.items():
                rows.append({"settlementDate": date, "settlementPeriod": period,
                             "approx_cost_gbp": 10.0, "model": model,
                             "prediction": prediction})

    class Lear:
        TARGET = "approx_cost_gbp"

        @staticmethod
        def diebold_mariano(first, second, h):
            return 0.0, 1.0, 0.0

    metrics, dm = module.score(pd.DataFrame(rows), Lear())
    assert set(metrics["model"]) == {"baseline", "demand", "wind", "demand_wind"}
    assert len(dm) == 6
