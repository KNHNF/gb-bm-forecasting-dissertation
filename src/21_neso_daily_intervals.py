"""Checkpointed daily split-conformal intervals for the fixed NESO holdout."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
HOLDOUT_PREDICTIONS = PROC / "neso_daily_model_holdout.parquet"
CALIBRATION_PREDICTIONS = PROC / "neso_daily_interval_calibration.parquet"
INTERVAL_PREDICTIONS = PROC / "neso_daily_interval_holdout.parquet"
METRICS = RESULTS / "21_neso_daily_interval_metrics.csv"
HOLDOUT_DAYS = 365
CHUNK_SIZE = 25
CONFIDENCE_LEVELS = (0.80, 0.90)


def load_models_module():
    spec = importlib.util.spec_from_file_location("neso_models", ROOT / "src" / "19_neso_daily_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibration_rows(frame: pd.DataFrame) -> pd.DataFrame:
    usable = frame.loc[frame["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    return usable.iloc[-2 * HOLDOUT_DAYS:-HOLDOUT_DAYS].copy()


def chunk_path(chunk: int) -> Path:
    return PROC / f"neso_daily_interval_calibration_chunk_{chunk:02d}.parquet"


def rolling_calibration_chunk(frame: pd.DataFrame, chunk: int) -> pd.DataFrame:
    models = load_models_module()
    calibration = calibration_rows(frame)
    start = chunk * CHUNK_SIZE
    rows = calibration.iloc[start:start + CHUNK_SIZE]
    if rows.empty:
        raise ValueError(f"calibration chunk {chunk} is outside the 365-day window")
    usable = frame.loc[frame["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    predictions = []
    for _, row in rows.iterrows():
        train = usable.loc[usable["date"] < row["date"]].tail(models.CALIBRATION_ROWS)
        x_train = train[models.FEATURE_COLUMNS].to_numpy(dtype=float)
        x_row = row[models.FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)
        y_train = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        ridge = models.make_pipeline(models.StandardScaler(), models.RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]))
        ridge.fit(x_train, y_train)
        xgb = models.XGBRegressor(**models.XGB_PARAMS)
        xgb.fit(x_train, y_train)
        predictions.append({
            "date": row["date"],
            "actual_neso_daily_cost_gbp": row["neso_daily_cost_gbp"],
            "pred_ridge": ridge.predict(x_row)[0],
            "pred_xgb": xgb.predict(x_row)[0],
        })
    return pd.DataFrame(predictions)


def conformal_radius(residuals: np.ndarray, confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    rank = int(np.ceil((len(residuals) + 1) * confidence))
    rank = min(rank, len(residuals))
    return float(np.sort(np.abs(residuals))[rank - 1])


def interval_metrics(actual: np.ndarray, prediction: np.ndarray, radius: float, confidence: float) -> dict[str, float | int]:
    covered = np.abs(actual - prediction) <= radius
    spike = actual >= np.quantile(actual, 0.90)
    return {
        "confidence": confidence,
        "radius_gbp": radius,
        "coverage": float(covered.mean()),
        "mean_interval_width_gbp": 2 * radius,
        "spike_day_count": int(spike.sum()),
        "spike_day_coverage": float(covered[spike].mean()),
    }


def finalise(frame: pd.DataFrame) -> pd.DataFrame:
    expected = calibration_rows(frame)["date"].reset_index(drop=True)
    chunks = sorted(PROC.glob("neso_daily_interval_calibration_chunk_*.parquet"))
    if not chunks:
        raise ValueError("no calibration chunks found")
    calibration = pd.concat([pd.read_parquet(path) for path in chunks], ignore_index=True).sort_values("date")
    if calibration["date"].duplicated().any() or not calibration["date"].reset_index(drop=True).equals(expected):
        raise ValueError("calibration chunks must contain each expected pre-holdout date exactly once")
    holdout = pd.read_parquet(HOLDOUT_PREDICTIONS).copy()
    rows = []
    for model in ("ridge", "xgb"):
        prediction_column = f"pred_{model}"
        residuals = (calibration["actual_neso_daily_cost_gbp"] - calibration[prediction_column]).to_numpy()
        for confidence in CONFIDENCE_LEVELS:
            radius = conformal_radius(residuals, confidence)
            level = int(confidence * 100)
            holdout[f"{model}_lower_{level}"] = holdout[prediction_column] - radius
            holdout[f"{model}_upper_{level}"] = holdout[prediction_column] + radius
            rows.append({"model": f"{model}_daily", "calibration_days": len(calibration), **interval_metrics(
                holdout["actual_neso_daily_cost_gbp"].to_numpy(), holdout[prediction_column].to_numpy(), radius, confidence
            )})
    calibration.to_parquet(CALIBRATION_PREDICTIONS, index=False)
    holdout.to_parquet(INTERVAL_PREDICTIONS, index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS, index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--finalise", action="store_true")
    args = parser.parse_args()
    if (args.chunk is None) == (not args.finalise):
        raise ValueError("choose exactly one of --chunk or --finalise")
    frame = pd.read_parquet(FEATURES)
    if args.chunk is not None:
        predictions = rolling_calibration_chunk(frame, args.chunk)
        predictions.to_parquet(chunk_path(args.chunk), index=False)
        print(f"saved chunk {args.chunk}: {len(predictions)} days")
    else:
        print(finalise(frame).to_string(index=False, float_format=lambda value: f"{value:,.4f}"))


if __name__ == "__main__":
    main()