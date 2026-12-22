"""Pre-holdout calibration and evaluation of an ex-ante adaptive ensemble."""

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CHUNKS = PROC / "neso_adaptive_ensemble_calibration_chunks"
CALIBRATION_DAYS = 365
HOLDOUT_DAYS = 332
WEIGHT_WINDOW_DAYS = 60
WEIGHTS = np.arange(0.0, 1.01, 0.05)


def load_model_module():
    spec = importlib.util.spec_from_file_location("neso_models", SRC / "19_neso_daily_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = pd.read_parquet(PROC / "neso_daily_features.parquet")
    embedded = pd.read_parquet(PROC / "neso_embedded_wind_solar_ex_ante.parquet")
    frame = base.merge(
        embedded[["date", "embedded_wind_forecast_mean_mw", "embedded_solar_forecast_mean_mw"]],
        on="date",
        how="inner",
    ).dropna().sort_values("date").reset_index(drop=True)
    holdout = frame.iloc[-HOLDOUT_DAYS:].copy()
    calibration = frame.loc[frame["date"] < holdout["date"].min()].tail(CALIBRATION_DAYS).copy()
    return frame, calibration, holdout


def chunk_count() -> int:
    _, calibration, _ = load_frame()
    return math.ceil(len(calibration) / 10)


def run_chunk(chunk: int) -> pd.DataFrame:
    frame, calibration, _ = load_frame()
    start = chunk * 10
    target = calibration.iloc[start:start + 10]
    if target.empty:
        raise ValueError(f"chunk must be between 0 and {chunk_count() - 1}")
    model = load_model_module()
    columns = model.FEATURE_COLUMNS + [
        "embedded_wind_forecast_mean_mw", "embedded_solar_forecast_mean_mw"
    ]
    predictions = []
    for _, row in target.iterrows():
        train = frame.loc[frame["date"] < row["date"]].tail(model.CALIBRATION_ROWS)
        fitted = XGBRegressor(**model.XGB_PARAMS)
        fitted.fit(train[columns].to_numpy(dtype=float), train["neso_daily_cost_gbp"].to_numpy(dtype=float))
        predictions.append({
            "date": row["date"],
            "actual": row["neso_daily_cost_gbp"],
            "pred_embedded_xgb": fitted.predict(row[columns].to_numpy(dtype=float).reshape(1, -1))[0],
            "pred_lag1": row["cost_lag1_gbp"],
        })
    result = pd.DataFrame(predictions)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    result.to_parquet(CHUNKS / f"chunk_{chunk:02d}.parquet", index=False)
    return result


def choose_weight(history: pd.DataFrame) -> float:
    scores = [
        np.mean(np.abs(history["actual"] - (weight * history["pred_embedded_xgb"] + (1 - weight) * history["pred_lag1"])))
        for weight in WEIGHTS
    ]
    return float(WEIGHTS[int(np.argmin(scores))])


def evaluate_adaptive(calibration: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    history = calibration.copy()
    predictions = []
    for _, row in holdout.iterrows():
        weight = choose_weight(history.tail(WEIGHT_WINDOW_DAYS))
        ensemble = weight * row["pred_embedded_xgb"] + (1 - weight) * row["pred_lag1"]
        predictions.append({**row.to_dict(), "embedded_weight": weight, "pred_adaptive_ensemble": ensemble})
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
    return pd.DataFrame(predictions)


def finalise() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _, expected, _ = load_frame()
    files = sorted(CHUNKS.glob("chunk_*.parquet"))
    calibration = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    if calibration["date"].duplicated().any() or set(calibration["date"]) != set(expected["date"]):
        raise ValueError("calibration chunks must contain each expected date exactly once")
    existing = pd.read_parquet(PROC / "neso_embedded_sensitivity_predictions.parquet")
    xgb = existing.loc[existing["model"] == "embedded", ["date", "actual", "prediction"]].rename(columns={"prediction": "pred_embedded_xgb"})
    _, _, holdout_features = load_frame()
    holdout = xgb.merge(holdout_features[["date", "cost_lag1_gbp"]], on="date", how="inner").rename(columns={"cost_lag1_gbp": "pred_lag1"})
    if len(holdout) != HOLDOUT_DAYS:
        raise ValueError("holdout predictions must match the 332-day embedded sensitivity sample")
    predictions = evaluate_adaptive(calibration.sort_values("date"), holdout.sort_values("date"))
    rows = []
    for name, column in (("embedded_xgb", "pred_embedded_xgb"), ("lag1", "pred_lag1"), ("adaptive_ensemble", "pred_adaptive_ensemble")):
        error = predictions["actual"] - predictions[column]
        rows.append({"model": name, "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error ** 2)), "n_days": len(predictions)})
    metrics = pd.DataFrame(rows)
    lear = importlib.import_module("05_lear_baseline")
    dm, p_value, loss_difference = lear.diebold_mariano(
        predictions["actual"] - predictions["pred_adaptive_ensemble"],
        predictions["actual"] - predictions["pred_embedded_xgb"], h=1
    )
    comparison = pd.DataFrame([{
        "comparison": "adaptive_ensemble_vs_embedded_xgb", "n_days": len(predictions),
        "dm_statistic": dm, "p_value": p_value,
        "mean_absolute_loss_difference_gbp": loss_difference,
        "better_by_absolute_loss": "adaptive_ensemble" if loss_difference < 0 else "embedded_xgb",
        "statistically_significant_at_5pct": p_value < 0.05,
        "mean_embedded_weight": predictions["embedded_weight"].mean(),
    }])
    predictions.to_parquet(PROC / "neso_adaptive_ensemble_holdout.parquet", index=False)
    metrics.to_csv(RESULTS / "27_neso_adaptive_ensemble_metrics.csv", index=False)
    comparison.to_csv(RESULTS / "27_neso_adaptive_ensemble_comparison.csv", index=False)
    return predictions, metrics, comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--finalise", action="store_true")
    args = parser.parse_args()
    if (args.chunk is None) == (not args.finalise):
        raise ValueError("provide exactly one of --chunk or --finalise")
    if args.finalise:
        _, metrics, comparison = finalise()
        print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))
        print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))
    else:
        print(f"saved calibration chunk {args.chunk}: {len(run_chunk(args.chunk))} days")


if __name__ == "__main__":
    main()
