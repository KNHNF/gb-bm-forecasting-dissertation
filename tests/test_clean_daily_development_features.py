import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("clean_features", ROOT / "src" / "233_build_clean_daily_development_features.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def source_frame(columns, late=False, gas=False):
    dates = pd.date_range("2025-01-01", periods=3)
    cutoff = dates.tz_localize("Europe/London").tz_convert("UTC")
    frame = pd.DataFrame({"delivery_date": dates, "source_available_at_utc": cutoff - pd.Timedelta(hours=1), "cutoff_utc": cutoff, "cutoff_rule": mod.CUTOFF_RULE})
    for column in columns:
        frame[column] = 1.0
    if late:
        frame.loc[0, "source_available_at_utc"] = cutoff[0]
    if gas:
        frame["sap_source"] = "national_gas_first_published"
    return frame


def inputs(late_source=None):
    dates = pd.date_range("2025-01-01", periods=3)
    target = pd.DataFrame({"date": dates, "neso_daily_cost_gbp": 10.0, "is_complete_settlement_day": True})
    result = {}
    for name, (_, columns) in mod.SOURCES.items():
        result[name] = source_frame(columns, late=name == late_source, gas=name == "gas")
    return target, result


def test_build_keeps_only_clean_sources_and_completeness_flags():
    target, sources = inputs()
    out = mod.build(target, sources)
    assert out["is_core_complete"].all()
    assert out["is_wider_complete"].all()
    assert out["is_br_complete"].all()
    assert "cost_lag14_gbp" not in out
    assert out["cutoff_rule"].eq(mod.CUTOFF_RULE).all()


def test_late_source_value_rejected():
    target, sources = inputs(late_source="ndf")
    with pytest.raises(ValueError, match="pre-cut-off"):
        mod.build(target, sources)


def test_calendar_known_in_advance_can_use_its_explicit_basis():
    target, sources = inputs()
    sources["school"]["asof_basis"] = "calendar_known_in_advance"
    sources["school"]["source_available_at_utc"] = sources["school"]["cutoff_utc"]
    out = mod.build(target, sources)
    assert out["is_core_complete"].all()


def test_ons_gas_fallback_is_not_in_wider_candidate():
    target, sources = inputs()
    sources["gas"].loc[1, "sap_source"] = "ons_2021_edition_lag7d"
    out = mod.build(target, sources)
    assert out.loc[1, "sap_latest_p_kwh"] != out.loc[1, "sap_latest_p_kwh"]
    assert not out.loc[1, "is_wider_complete"]
