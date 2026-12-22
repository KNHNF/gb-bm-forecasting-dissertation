import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("neso_intervals", ROOT / "src" / "21_neso_daily_intervals.py")
intervals = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(intervals)


def test_conformal_radius_uses_finite_sample_rank():
    assert intervals.conformal_radius(np.array([1.0, 2.0, 3.0, 4.0]), 0.80) == 4.0


def test_interval_metrics_reports_spike_coverage():
    result = intervals.interval_metrics(
        np.array([1.0, 2.0, 3.0, 10.0]), np.array([1.0, 3.0, 3.0, 8.0]), 1.0, 0.80
    )
    assert result["coverage"] == 0.75
    assert result["spike_day_count"] == 1
    assert result["spike_day_coverage"] == 0.0


def test_chunk_path_is_distinct_and_local():
    assert intervals.chunk_path(0) != intervals.chunk_path(1)
    assert intervals.chunk_path(0).parent == intervals.PROC