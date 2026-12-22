import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_neso_daily_target_has_one_row_per_date_and_component_total():
    module = load_module("neso_target", "14_build_neso_daily_target.py")
    periods = pd.DataFrame({
        "SETT_DATE": ["2024-01-01"] * 48 + ["2024-01-02"] * 47,
        "SETT_PERIOD": [*range(1, 49), *range(1, 48)],
        "fy": "2023/24", "neso_total": 21.0,
        **{name: i for i, name in enumerate(module.COMPONENTS, 1)},
    })
    daily = module.build_daily_target(periods)
    assert daily["date"].is_unique
    assert daily["is_complete_settlement_day"].tolist() == [True, False]
    assert daily["neso_daily_cost_gbp"].tolist() == [48 * 21, 47 * 21]

    periods.loc[0, "neso_total"] += 1
    with pytest.raises(ValueError, match="component sum"):
        module.build_daily_target(periods)


def test_source_ledger_rejects_outturn_and_unverified_demand():
    module = load_module("neso_sources", "15_audit_ex_ante_sources.py")
    ledger = pd.DataFrame(module.SOURCES).set_index("feature_family")

    assert ledger.loc["interconnector_flow", "historical_status"] == "rejected_outturn"
    assert ledger.loc["day_ahead_demand", "historical_status"] == "rejected_pending_archive"
