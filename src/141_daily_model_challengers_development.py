"""Development-only daily model challenger comparison before final selection."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HOLDOUT_DAYS = 365
DEV_DAYS = 180
CALIBRATION_DAYS = 730
FEATURES = ["cost_lag1_gbp", "cost_lag7_gbp", "wind_forecast_mean_mw", "wind_forecast_peak_mw", "wind_capacity_mean_mw", "availability_total_mw", "day_of_week", "month_sin", "month_cos"]


def make_models():
    return {
        "xgb": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.8, random_state=42, n_jobs=-1),
        "hist_gradient": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42),
    }


def run(frame: pd.DataFrame) -> pd.DataFrame:
    usable = frame.loc[frame["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    dev = usable.iloc[-(HOLDOUT_DAYS + DEV_DAYS):-HOLDOUT_DAYS]
    rows = []
    for _, row in dev.iterrows():
        train = usable.loc[usable["date"] < row["date"]].tail(CALIBRATION_DAYS)
        x_train = train[FEATURES].to_numpy(dtype=float)
        y_train = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        x_row = row[FEATURES].to_numpy(dtype=float).reshape(1, -1)
        record = {"date": row["date"], "actual": row["neso_daily_cost_gbp"], "lag1": row["cost_lag1_gbp"]}
        for name, model in make_models().items():
            model.fit(x_train, y_train)
            record[name] = model.predict(x_row)[0]
        rows.append(record)
    return pd.DataFrame(rows)


def main():
    predictions = run(pd.read_parquet(PROC / "neso_daily_features.parquet"))
    metrics = []
    for column in ["lag1", "xgb", "extra_trees", "hist_gradient"]:
        metrics.append({"model": column, "mae": mean_absolute_error(predictions.actual, predictions[column]), "rmse": mean_squared_error(predictions.actual, predictions[column]) ** 0.5})
    predictions.to_parquet(PROC / "141_daily_challenger_predictions_development.parquet", index=False)
    pd.DataFrame(metrics).to_csv(RESULTS / "141_daily_challenger_metrics_development.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
