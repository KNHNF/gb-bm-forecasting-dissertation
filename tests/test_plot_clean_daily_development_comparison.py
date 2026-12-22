import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("plot_comparison", ROOT / "src" / "236_plot_clean_daily_development_comparison.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_matched_wider_rows_selects_two_same_window_rows():
    rows = pd.DataFrame({
        "family": ["source_addition", "source_addition", "source_addition"],
        "reference_group": ["core", "core", "wider"],
        "candidate_group": ["wider", "wider", "br"],
        "reference_arm": ["ridge", "hist_gradient_boosting", "ridge"],
        "candidate_arm": ["ridge", "hist_gradient_boosting", "ridge"],
        "n_days": [10, 10, 5],
        "date_min": ["2025-01-01", "2025-01-01", "2025-02-01"],
        "date_max": ["2025-01-10", "2025-01-10", "2025-02-05"],
    })
    result = mod.matched_wider_rows(rows)
    assert result["reference_arm"].tolist() == ["ridge", "hist_gradient_boosting"]
    assert result["n_days"].tolist() == [10, 10]
