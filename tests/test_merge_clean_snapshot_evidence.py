import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('merge',ROOT/'src'/'249_merge_clean_snapshot_evidence.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
def test_school_holiday_is_required_for_clean_snapshot():
    assert 'school_holiday_share' in mod.REQUIRED

def test_required_set_covers_every_market_block():
    assert {'wind_da_earliest_mw','da_solar_mean_mw','ndf_mean_mw','dc_dch_efa_sum','ic_trades_dm1_count','sap_latest_p_kwh'}.issubset(mod.REQUIRED)
