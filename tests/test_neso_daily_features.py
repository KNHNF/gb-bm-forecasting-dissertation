import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("neso_features", ROOT / "src" / "17_build_neso_daily_features.py")
features = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(features)


def test_daily_availability_rejects_conflicting_same_day_values():
    frame = pd.DataFrame({
        "settlementDate": ["2024-01-01", "2024-01-01"], "avail_sum": [100.0, 200.0],
    })
    try:
        features.daily_availability(frame)
    except ValueError as error:
        assert "not constant" in str(error)
    else:
        raise AssertionError("conflicting availability should fail")


def test_daily_lag_is_null_after_a_missing_target_date():
    target = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-03"]),
        "neso_daily_cost_gbp": [10.0, 30.0],
        "is_complete_settlement_day": [True, True],
    })
    wind = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-03"]),
                         "is_complete_settlement_day": [True, True],
                         "wind_forecast_mean_mw": [1.0, 1.0],
                         "wind_forecast_peak_mw": [1.0, 1.0],
                         "wind_capacity_mean_mw": [1.0, 1.0],
                         "settlement_periods": [48, 48],
                         "forecast_timestamp_used": pd.to_datetime(["2023-12-31", "2024-01-02"], utc=True)})
    availability = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-03"]),
                                 "availability_total_mw": [1.0, 1.0]})

    built = features.build_features(target, wind, availability)
    assert pd.isna(built.loc[built["date"] == pd.Timestamp("2024-01-03"), "cost_lag1_gbp"].iloc[0])
