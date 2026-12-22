"""
FastAPI microservice wrapping the day-ahead (h=48) XGBoost forecaster.

career/build-projects.json id "diss-fastapi-service". Endpoints:
  GET  /health    liveness + model metadata
  POST /forecast  {"date": "YYYY-MM-DD"} -> per-settlement-period forecast
                  for that date, plus the realised approx_cost_gbp (this is
                  a historical dataset, not a live feed, so "actual" is
                  already known and returned for comparison, same as the
                  dissertation's own evaluation scripts do).

Every response carries the model version in the `X-Model-Version` header
(see model.Forecaster.model_version) so a caller can tell which trained
configuration served a given forecast without parsing the response body.

Run: uvicorn service.app:app --reload --app-dir <repo root>
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from .model import Forecaster

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["forecaster"] = Forecaster()
    yield
    _state.clear()


app = FastAPI(
    title="GB BM Cost Forecaster",
    description="Day-ahead (h=48) XGBoost forecaster for aggregate GB "
                "Balancing Mechanism cost (proxy target approx_cost_gbp).",
    version="0.1.0",
    lifespan=lifespan,
)


class ForecastRequest(BaseModel):
    date: str = Field(..., description="Settlement date to forecast, YYYY-MM-DD")


@app.get("/health")
def health(response: Response):
    fc: Forecaster = _state["forecaster"]
    response.headers["X-Model-Version"] = fc.model_version
    min_d, max_d = fc.available_range()
    return {
        "status": "ok",
        "model_version": fc.model_version,
        "horizon_sp": 48,
        "n_train_rows": fc.n_train_rows,
        "training_window": {
            "start": fc.train_start.date().isoformat(),
            "end": fc.train_end.date().isoformat(),
        },
        "feature_table_range": {"min_date": min_d, "max_date": max_d},
    }


@app.post("/forecast")
def forecast(req: ForecastRequest, response: Response):
    fc: Forecaster = _state["forecaster"]
    response.headers["X-Model-Version"] = fc.model_version
    try:
        preds = fc.predict_day(req.date)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return {
        "date": req.date,
        "model_version": fc.model_version,
        "horizon_sp": 48,
        "n_periods": len(preds),
        "predictions": preds.to_dict(orient="records"),
    }
