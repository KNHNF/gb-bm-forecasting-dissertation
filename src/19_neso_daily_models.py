"""Rolling daily Ridge and XGBoost evaluation on the fixed NESO holdout."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
PREDICTIONS = PROC / "neso_daily_model_holdout.parquet"
METRICS = RESULTS / "19_neso_daily_model_metrics.csv"
HOLDOUT_DAYS = 365
CALIBRATION_ROWS = 730
FEATURE_COLUMNS = [
    "cost_lag1_gbp", "cost_lag7_gbp", "wind_forecast_mean_mw",
    "wind_forecast_peak_mw", "wind_capacity_mean_mw", "availability_total_mw",
    "day_of_week", "month_sin", "month_cos",
]
XGB_PARAMS = {
    "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "random_state": 42, "n_jobs": -1,
}


def evaluate(actual: np.ndarray, prediction: np.ndarray, name: str) -> dict:
    error = actual - prediction
    return {"model": name, "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error ** 2))}


def run_models(frame: pd.DataFrame) -> pd.DataFrame:
    usable = frame.loc[frame["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    holdout = usable.iloc[-HOLDOUT_DAYS:].copy()
    predictions = []
    for _, row in holdout.iterrows():
        train = usable.loc[usable["date"] < row["date"]].tail(CALIBRATION_ROWS)
        x_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
        x_row = row[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)
        y_train = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]))
        ridge.fit(x_train, y_train)
        xgb = XGBRegressor(**XGB_PARAMS)
        xgb.fit(x_train, y_train)
        predictions.append({
            "date": row["date"],
            "actual_neso_daily_cost_gbp": row["neso_daily_cost_gbp"],
            "baseline_lag1_gbp": row["cost_lag1_gbp"],
            "baseline_lag7_gbp": row["cost_lag7_gbp"],
            "pred_ridge": ridge.predict(x_row)[0],
            "pred_xgb": xgb.predict(x_row)[0],
        })
    return pd.DataFrame(predictions)


def main() -> None:
    predictions = run_models(pd.read_parquet(FEATURES))
    y = predictions["actual_neso_daily_cost_gbp"].to_numpy()
    metrics = pd.DataFrame([
        evaluate(y, predictions["baseline_lag1_gbp"].to_numpy(), "lag1_daily"),
        evaluate(y, predictions["baseline_lag7_gbp"].to_numpy(), "lag7_daily"),
        evaluate(y, predictions["pred_ridge"].to_numpy(), "ridge_daily"),
        evaluate(y, predictions["pred_xgb"].to_numpy(), "xgb_daily"),
    ])
    predictions.to_parquet(PREDICTIONS, index=False)
    metrics.to_csv(METRICS, index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))


if __name__ == "__main__":
    main()
