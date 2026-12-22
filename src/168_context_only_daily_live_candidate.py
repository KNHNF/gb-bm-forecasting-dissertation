"""Evaluate a no-lag daily candidate for a prospective h=48 trial.

This is development-only evidence. It does not alter the protected holdout or
replace the lagged headline model.
"""

from pathlib import Path

import importlib.util
import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
DEVELOPMENT_START = pd.Timestamp("2024-01-01")
DEVELOPMENT_END = pd.Timestamp("2024-12-31")
CALIBRATION_ROWS = 730
CONTEXT_ONLY_COLUMNS = [
    "wind_forecast_mean_mw", "wind_forecast_peak_mw", "wind_capacity_mean_mw",
    "availability_total_mw", "day_of_week", "month_sin", "month_cos",
]


def load_daily_module():
    spec = importlib.util.spec_from_file_location("daily_models", ROOT / "src" / "19_neso_daily_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_development_data(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"])
    required = ["date", "neso_daily_cost_gbp", *CONTEXT_ONLY_COLUMNS]
    missing = set(required).difference(work.columns)
    if missing:
        raise ValueError(f"Feature table is missing columns: {sorted(missing)}")
    return work.loc[
        work["date"].between(DEVELOPMENT_START, DEVELOPMENT_END)
        & work[required].notna().all(axis=1)
    ].sort_values("date").reset_index(drop=True)


def run_candidate(frame: pd.DataFrame) -> pd.DataFrame:
    daily = load_daily_module()
    usable = frame.dropna(subset=["neso_daily_cost_gbp", *CONTEXT_ONLY_COLUMNS]).sort_values("date").reset_index(drop=True)
    development = select_development_data(usable)
    rows = []
    for _, test in development.iterrows():
        train = usable.loc[usable["date"] < test["date"]].tail(CALIBRATION_ROWS)
        if len(train) != CALIBRATION_ROWS:
            continue
        lag7 = train.loc[
            train["date"].eq(test["date"] - pd.Timedelta(days=7)),
            "neso_daily_cost_gbp",
        ]
        if lag7.empty:
            continue
        model = XGBRegressor(**daily.XGB_PARAMS)
        model.fit(train[CONTEXT_ONLY_COLUMNS], train["neso_daily_cost_gbp"])
        rows.append({
            "date": test["date"],
            "actual_neso_daily_cost_gbp": test["neso_daily_cost_gbp"],
            "seasonal_naive_gbp": lag7.iloc[0],
            "pred_context_only_xgb": model.predict(test[CONTEXT_ONLY_COLUMNS].to_numpy(dtype=float).reshape(1, -1))[0],
        })
    return pd.DataFrame(rows)


def metrics(actual: np.ndarray, predicted: np.ndarray, name: str) -> dict:
    return {
        "model": name,
        "MAE": float(np.abs(actual - predicted).mean()),
        "RMSE": float(np.sqrt(np.mean((actual - predicted) ** 2))),
    }


def main() -> None:
    predictions = run_candidate(pd.read_parquet(FEATURES))
    if predictions.empty:
        raise RuntimeError("No development predictions were produced.")
    actual = predictions["actual_neso_daily_cost_gbp"].to_numpy()
    report = pd.DataFrame([
        metrics(actual, predictions["seasonal_naive_gbp"].to_numpy(), "lag7_daily"),
        metrics(actual, predictions["pred_context_only_xgb"].to_numpy(), "context_only_xgb"),
    ])
    predictions.to_parquet(RESULTS / "168_context_only_daily_development_predictions.parquet", index=False)
    report.to_csv(RESULTS / "168_context_only_daily_development_metrics.csv", index=False)
    print(report.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))


if __name__ == "__main__":
    main()
