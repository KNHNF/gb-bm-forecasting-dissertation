import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "embedded_comparison", ROOT / "src" / "26_neso_embedded_sensitivity_comparison.py"
)
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


def test_compare_reports_metrics_and_embedded_improvement():
    actual = np.arange(20, dtype=float)
    baseline = actual + 4.0
    embedded = actual + np.tile([1.0, 2.0], 10)

    result = comparison.compare(actual, baseline, embedded)

    assert result.loc[0, "n_days"] == 20
    assert result.loc[0, "comparison"] == "embedded_vs_baseline"
    assert result.loc[0, "embedded_mae_gbp"] < result.loc[0, "baseline_mae_gbp"]
    assert result.loc[0, "better_by_absolute_loss"] == "embedded"
