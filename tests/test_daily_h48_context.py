import importlib.util
from datetime import date
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[1] / "src" / "149_fetch_daily_h48_context.py"
spec = importlib.util.spec_from_file_location("daily_h48_context", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_record_for_day_excludes_other_delivery_days():
    rows = [
        {"forecastDate": "2025-01-03", "margin": 100},
        {"forecastDate": "2025-01-04", "margin": 200},
    ]
    result = module.record_for_day(rows, date(2025, 1, 3))
    assert result == [{"forecastDate": "2025-01-03", "margin": 100}]


def test_h48_cutoff_is_one_calendar_day_before_delivery():
    class FakeSession:
        def get(self, url, params, timeout):
            assert params["publishTime"] == "2025-01-02T00:00:00Z"
            return FakeResponse()

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": []}

    result = module.daily_record(FakeSession(), date(2025, 1, 3))
    assert result["forecast_cutoff_utc"] == "2025-01-02T00:00:00+00:00"


def test_daily_record_rejects_late_publication():
    class FakeSession:
        def get(self, url, params, timeout):
            return FakeResponse()

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"forecastDate": "2025-01-03", "publishTime": "2025-01-02T00:01:00Z"}]}

    with pytest.raises(ValueError, match="after the h=48 cut-off"):
        module.daily_record(FakeSession(), date(2025, 1, 3))
