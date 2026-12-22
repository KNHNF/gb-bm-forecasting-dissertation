"""Development-only residual correction for saved h=48 availability forecasts.

The correction learns daily residuals from strictly earlier out-of-sample
forecasts. The most recent 180 days remain unused for method selection.
"""

from pathlib import Path

import importlib.util
import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
ERROR_HISTORY_DAYS = 180
FINAL_RESERVE_DAYS = 180


def load_lear():
    spec = importlib.util.spec_from_file_location("lear", ROOT / "src" / "05_lear_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    base = pd.read_parquet(PROC / "features.parquet")
    availability = pd.read_parquet(PROC / "fou2t14d_day_ahead_london.parquet")
    predictions = pd.read_parquet(PROC / "predictions_fou2t14d_availability_h48_full.parquet")
    for frame in (base, availability, predictions):
        frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])

    availability_columns = [column for column in availability if column.startswith("avail_")]
    daily = base.merge(availability[["settlementDate"] + availability_columns], on="settlementDate", how="inner")
    daily = daily.groupby("settlementDate").agg(
        actual=("approx_cost_gbp", "sum"),
        lag48=("approx_cost_gbp_lag48", "sum"),
        niv=("netImbalanceVolume_lag48", "sum"),
        demand=("demand_mw_lag48", "mean"),
        wind=("wind_mw_lag48", "mean"),
        month=("month", "first"),
        day_of_week=("day_of_week", "first"),
        avail_sum=("avail_sum", "first"),
        avail_ccgt=("avail_CCGT", "first"),
        avail_nuclear=("avail_NUCLEAR", "first"),
        avail_wind=("avail_WIND", "first"),
    )
    point = predictions.loc[predictions["model"] == "availability"].groupby("settlementDate")["prediction"].sum()
    daily = daily.join(point.rename("availability_xgb")).dropna().sort_index()
    daily["base_residual"] = daily["actual"] - daily["availability_xgb"]

    feature_columns = [
        "availability_xgb", "lag48", "niv", "demand", "wind", "month", "day_of_week",
        "avail_sum", "avail_ccgt", "avail_nuclear", "avail_wind",
    ]
    validation = daily.iloc[ERROR_HISTORY_DAYS:-FINAL_RESERVE_DAYS]
    rows = []
    for day, row in validation.iterrows():
        history = daily.loc[daily.index < day].tail(ERROR_HISTORY_DAYS)
        model = XGBRegressor(
            n_estimators=100, max_depth=2, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=-1,
        )
        model.fit(history[feature_columns], history["base_residual"])
        correction = model.predict(row[feature_columns].to_frame().T)[0]
        rows.append({
            "settlementDate": day,
            "actual": row["actual"],
            "availability_xgb": row["availability_xgb"],
            "lag48": row["lag48"],
            "residual_corrected": row["availability_xgb"] + correction,
            "predicted_correction": correction,
        })

    output = pd.DataFrame(rows)
    lear = load_lear()
    metrics = []
    for model in ("availability_xgb", "lag48", "residual_corrected"):
        error = output["actual"] - output[model]
        metrics.append({
            "model": model,
            "MAE": np.mean(np.abs(error)),
            "RMSE": np.sqrt(np.mean(error ** 2)),
            "n_days": len(output),
        })
    dm = lear.diebold_mariano(
        output["actual"] - output["availability_xgb"],
        output["actual"] - output["residual_corrected"],
        h=1,
    )
    dm_output = pd.DataFrame([{
        "comparison": "availability_xgb_vs_residual_corrected",
        "dm_statistic": dm[0], "p_value": dm[1],
        "mean_absolute_loss_difference": dm[2], "n_days": len(output),
    }])
    RESULTS.mkdir(exist_ok=True)
    output.to_csv(RESULTS / "62_availability_residual_validation_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(RESULTS / "62_availability_residual_validation_metrics.csv", index=False)
    dm_output.to_csv(RESULTS / "62_availability_residual_validation_dm.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(dm_output.to_string(index=False))


if __name__ == "__main__":
    main()
