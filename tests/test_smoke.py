"""Exercise the service with synthetic inputs on a clean checkout."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"


def test_mlflow_utils_imports():
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import mlflow_utils  # noqa: F401


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from service import model
    from service.app import app

    folder = tmp_path_factory.mktemp("service")
    periods = pd.Series(range(48))
    pd.DataFrame({
        "settlementDate": "2024-01-01", "settlementPeriod": periods + 1,
        "approx_cost_gbp": periods * 10.0, "approx_cost_gbp_lag48": periods * 8.0,
        "hour": periods // 2, "half_hour": periods % 2, "day_of_week": 0,
        "month": 1, "is_weekend": 0, "season": 0,
    }).to_parquet(folder / "features.parquet")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model, "PROC", folder)
        with TestClient(app) as c:
            yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["horizon_sp"] == 48
    assert "X-Model-Version" in resp.headers


def test_forecast_known_date(client):
    health = client.get("/health").json()
    known_date = health["feature_table_range"]["max_date"]

    resp = client.post("/forecast", json={"date": known_date})
    assert resp.status_code == 200
    body = resp.json()
    assert body["date"] == known_date
    assert body["n_periods"] == 48
    assert len(body["predictions"]) == body["n_periods"]


def test_forecast_unknown_date_404(client):
    resp = client.post("/forecast", json={"date": "1900-01-01"})
    assert resp.status_code == 404
