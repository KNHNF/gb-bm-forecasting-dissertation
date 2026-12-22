import importlib.util
from pathlib import Path

import pandas as pd

MODULE = Path(__file__).parents[1] / "src" / "180_build_spike_case_atlas.py"
SPEC = importlib.util.spec_from_file_location("atlas", MODULE)
ATLAS = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(ATLAS)


def test_day_peaks_returns_one_period_per_day_in_cost_order():
    labels = pd.DataFrame({
        "settlementDate": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
        "settlementPeriod": [3, 4, 8, 9],
        "approx_cost_gbp": [100.0, 200.0, 300.0, 50.0],
        "proxy_spike_p95": [True, True, True, False],
    })
    result = ATLAS.select_day_peaks(labels)
    assert result.settlementDate.nunique() == 2
    assert result.settlementPeriod.tolist() == [8, 4]


def test_build_atlas_keeps_all_p95_periods_and_does_not_capture_by_default():
    labels = pd.DataFrame({
        "settlementDate": ["2024-01-01", "2024-01-01", "2024-01-02"],
        "settlementPeriod": [3, 4, 8],
        "approx_cost_gbp": [100.0, 200.0, 300.0],
        "proxy_spike_p95": [True, True, True],
    })
    all_spikes, detail = ATLAS.build_atlas(labels, remit=None)
    assert len(all_spikes) == 3
    assert detail.empty
    assert all_spikes.external_context_status.eq("not_researched").all()


def test_research_query_preserves_delivery_date_and_period():
    query = ATLAS.research_query(pd.Series({"settlementDate": "2024-03-10", "settlementPeriod": 12}))
    assert "2024-03-10" in query
    assert "12" in query
