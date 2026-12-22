import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "embedded_development", ROOT / "src" / "134_neso_embedded_development_sensitivity.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_development_selection_stays_before_fixed_holdout(monkeypatch):
    monkeypatch.setattr(module, "HOLDOUT_DAYS", 3)
    monkeypatch.setattr(module, "DEVELOPMENT_DAYS", 2)
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    base = pd.DataFrame({"date": dates, "is_feature_complete": True})
    embedded = pd.DataFrame({
        "date": dates,
        "embedded_wind_forecast_mean_mw": 1.0,
        "embedded_solar_forecast_mean_mw": 2.0,
    })

    selected = module.select_development_rows(base, embedded)

    assert selected["date"].tolist() == [pd.Timestamp("2024-01-06"), pd.Timestamp("2024-01-07")]
    assert selected["date"].max() < pd.Timestamp("2024-01-08")
