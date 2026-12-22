import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("tg", ROOT / "src" / "211_fetch_tigge_ensemble.py")
mod = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def test_latest_cycle_before_cutoff_bst():
    cycles = pd.to_datetime(["2025-07-01T00:00Z", "2025-07-01T12:00Z", "2025-07-02T00:00Z"])
    daily = mod.daily_from_cycles(mod.mock_fetch(cycles))
    out = mod.asof_features(daily, ["2025-07-02"]).iloc[0]
    # 00Z cycle of 2 Jul available at 06:00 UTC, after the 1 Jul 23:00 UTC cut-off, so 12Z of 1 Jul wins.
    assert out["source_cycle_utc"] == pd.Timestamp("2025-07-01T12:00Z")
    assert out["cutoff_utc"] == pd.Timestamp("2025-07-01T23:00Z")
    assert out["tigge_n_members"] == 3
    mod.assert_asof(mod.asof_features(daily, ["2025-07-02"]))

def test_gmt_cutoff_and_missing_cycle():
    cycles = pd.to_datetime(["2025-01-14T00:00Z", "2025-01-14T12:00Z"])
    daily = mod.daily_from_cycles(mod.mock_fetch(cycles))
    out = mod.asof_features(daily, ["2025-01-15"]).iloc[0]
    assert out["cutoff_utc"] == pd.Timestamp("2025-01-15T00:00Z")
    assert out["source_cycle_utc"] == pd.Timestamp("2025-01-14T12:00Z")
    empty = mod.asof_features(daily, ["2025-01-14"])  # cut-off before any cycle+lag
    assert len(empty) == 0

def test_credentials_gate():
    try:
        mod.require_credentials()
    except RuntimeError as err:
        assert "cdsapirc" in str(err)
    else:
        # Credentials present in this environment: fine, but the gate must still be callable.
        assert mod.credentials_path() is not None
