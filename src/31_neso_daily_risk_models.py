"""Rolling ex-ante probability forecasts for top-decile NESO daily cost risk."""

import argparse
import importlib.util
import math
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
LABELS = PROC / "neso_daily_risk_labels.parquet"
POINT_PREDICTIONS = PROC / "neso_daily_model_holdout.parquet"
CHUNKS = PROC / "neso_daily_risk_chunks"
OUT = PROC / "neso_daily_risk_holdout.parquet"
AUDIT = RESULTS / "31_neso_daily_risk_model_audit.csv"
HOLDOUT_DAYS = 365
CALIBRATION_ROWS = 730
CHUNK_DAYS = 10


def load_feature_columns() -> list[str]:
    spec = importlib.util.spec_from_file_location("neso_models", ROOT / "src" / "19_neso_daily_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FEATURE_COLUMNS


def load_labels() -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_parquet(LABELS).sort_values("date").reset_index(drop=True)
    holdout = labels.iloc[-HOLDOUT_DAYS:].copy()
    if holdout["spike_top10pct"].isna().any():
        raise ValueError("fixed holdout must have complete risk labels")
    return labels, holdout


def expected_chunk_count() -> int:
    _, holdout = load_labels()
    return math.ceil(len(holdout) / CHUNK_DAYS)


def run_chunk(chunk: int) -> pd.DataFrame:
    labels, holdout = load_labels()
    start = chunk * CHUNK_DAYS
    target = holdout.iloc[start:start + CHUNK_DAYS]
    if target.empty:
        raise ValueError(f"chunk must be between 0 and {expected_chunk_count() - 1}")
    columns = load_feature_columns()
    rows = []
    for _, row in target.iterrows():
        train = labels.loc[
            (labels["date"] < row["date"]) & labels["spike_top10pct"].notna()
        ].tail(CALIBRATION_ROWS)
        y_train = train["spike_top10pct"].astype(int).to_numpy()
        model = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            objective="binary:logistic",
            eval_metric="logloss",
        )
        model.fit(train[columns].to_numpy(dtype=float), y_train)
        probability = model.predict_proba(row[columns].to_numpy(dtype=float).reshape(1, -1))[0, 1]
        rows.append({
            "date": row["date"],
            "actual_spike": bool(row["spike_top10pct"]),
            "spike_threshold_gbp": row["risk_threshold_p90_gbp"],
            "risk_probability_xgb": probability,
            "risk_probability_base_rate": y_train.mean(),
            "train_rows": len(train),
            "train_spike_rate": y_train.mean(),
        })
    result = pd.DataFrame(rows)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    result.to_parquet(CHUNKS / f"chunk_{chunk:02d}.parquet", index=False)
    return result


def finalise() -> pd.DataFrame:
    _, expected = load_labels()
    files = sorted(CHUNKS.glob("chunk_*.parquet"))
    if not files:
        raise ValueError("no risk-model chunks found")
    risk = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    if risk["date"].duplicated().any() or set(risk["date"]) != set(expected["date"]):
        raise ValueError("risk-model chunks must contain each fixed holdout date exactly once")
    points = pd.read_parquet(POINT_PREDICTIONS)[["date", "pred_xgb"]]
    result = risk.merge(points, on="date", how="inner")
    if len(result) != HOLDOUT_DAYS:
        raise ValueError("risk outputs must align to the 365-day point-forecast holdout")
    result["point_forecast_alert"] = result["pred_xgb"] > result["spike_threshold_gbp"]
    result["risk_alert_at_50pct"] = result["risk_probability_xgb"] >= 0.50
    result = result.sort_values("date").reset_index(drop=True)
    result.to_parquet(OUT, index=False)
    audit = pd.DataFrame([{
        "n_days": len(result),
        "date_min": result["date"].min().date().isoformat(),
        "date_max": result["date"].max().date().isoformat(),
        "mean_predicted_risk": result["risk_probability_xgb"].mean(),
        "mean_training_rows": result["train_rows"].mean(),
        "alerts_at_50pct": int(result["risk_alert_at_50pct"].sum()),
    }])
    audit.to_csv(AUDIT, index=False)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--finalise", action="store_true")
    args = parser.parse_args()
    if (args.chunk is None) == (not args.finalise):
        raise ValueError("provide exactly one of --chunk or --finalise")
    if args.finalise:
        print(finalise().to_string(index=False))
    else:
        print(f"saved risk chunk {args.chunk}: {len(run_chunk(args.chunk))} days")


if __name__ == "__main__":
    main()
