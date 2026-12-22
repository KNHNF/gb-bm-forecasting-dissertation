import importlib.util
from pathlib import Path

import pandas as pd
import pytest

script = Path(__file__).resolve().parents[1] / "src" / "142_capture_live_context.py"
spec = importlib.util.spec_from_file_location("live_context", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_elexon_demand_requires_pre_cutoff_publish_time():
    payload = {"data": [{"forecastDate": "2026-10-16", "publishTime": "2026-10-13T13:45:00Z", "nationalDemand": 33020}]}
    result = module.select_for_date("elexon_daily_demand", payload, pd.Timestamp("2026-10-16"), pd.Timestamp("2026-10-14T00:00:00Z"))
    assert len(result) == 1


def test_opmr_selects_latest_pre_cutoff_issue():
    content = b"Date,Publish Date,OPMR total\n2026-10-16,2026-10-14T10:00:00Z,100\n2026-10-16,2026-10-15T10:00:00Z,200\n"
    result = module.select_opmr_for_date(content, pd.Timestamp("2026-10-16"), pd.Timestamp("2026-10-15T00:00:00Z"))
    assert len(result) == 1
    assert result["OPMR total"].iloc[0] == 100


def test_fou2t14d_selects_latest_pre_cutoff_record_per_fuel():
    payload = {"data": [
        {"forecastDate": "2026-10-16", "publishTime": "2026-10-14T00:00:00Z", "fuelType": "CCGT", "outputUsable": 10, "interconnectorName": None, "systemZone": None},
        {"forecastDate": "2026-10-16", "publishTime": "2026-10-15T12:00:00Z", "fuelType": "CCGT", "outputUsable": 20, "interconnectorName": None, "systemZone": None},
        {"forecastDate": "2026-10-16", "publishTime": "2026-10-16T01:00:00Z", "fuelType": "CCGT", "outputUsable": 30, "interconnectorName": None, "systemZone": None},
    ]}
    result = module.select_fou2t14d_for_date(payload, pd.Timestamp("2026-10-16"), pd.Timestamp("2026-10-16T00:00:00Z"))
    assert result["outputUsable"].tolist() == [20]


def test_capture_rejects_a_run_before_delivery_day_cutoff():
    with pytest.raises(ValueError, match="at or after the delivery-day cut-off"):
        module.validate_capture_time(
            pd.Timestamp("2026-10-15T23:59:00Z").to_pydatetime(),
            pd.Timestamp("2026-10-16T00:00:00Z"),
        )
