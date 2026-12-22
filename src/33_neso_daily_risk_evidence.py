"""Create deterministic feature-contribution records for daily risk forecasts."""

import argparse
import importlib.util
import math
from pathlib import Path

import pandas as pd
from xgboost import DMatrix, XGBClassifier

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
LABELS = PROC / "neso_daily_risk_labels.parquet"
RISK = PROC / "neso_daily_risk_holdout.parquet"
CHUNKS = PROC / "neso_daily_risk_evidence_chunks"
OUT = PROC / "neso_daily_risk_evidence.parquet"
HOLDOUT_DAYS = 365
CALIBRATION_ROWS = 730
CHUNK_DAYS = 10


def feature_columns() -> list[str]:
    spec = importlib.util.spec_from_file_location("risk_models", ROOT / "src" / "31_neso_daily_risk_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_feature_columns()


def parameters() -> dict:
    return {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 42, "n_jobs": -1, "objective": "binary:logistic", "eval_metric": "logloss"}


def run_chunk(chunk: int) -> pd.DataFrame:
    labels = pd.read_parquet(LABELS).sort_values("date").reset_index(drop=True)
    risk = pd.read_parquet(RISK).sort_values("date").reset_index(drop=True)
    target = risk.iloc[chunk * CHUNK_DAYS:(chunk + 1) * CHUNK_DAYS]
    if target.empty:
        raise ValueError(f"chunk must be between 0 and {math.ceil(HOLDOUT_DAYS / CHUNK_DAYS) - 1}")
    columns = feature_columns()
    rows = []
    for _, record in target.iterrows():
        row = labels.loc[labels["date"] == record["date"]].iloc[0]
        train = labels.loc[(labels["date"] < row["date"]) & labels["spike_top10pct"].notna()].tail(CALIBRATION_ROWS)
        model = XGBClassifier(**parameters())
        model.fit(train[columns].to_numpy(float), train["spike_top10pct"].astype(int).to_numpy())
        values = row[columns].to_numpy(float).reshape(1, -1)
        contributions = model.get_booster().predict(DMatrix(values), pred_contribs=True)[0][:-1]
        top = sorted(zip(columns, values[0], contributions), key=lambda item: abs(item[2]), reverse=True)[:3]
        rows.append({
            "date": row["date"], "risk_probability_xgb": record["risk_probability_xgb"],
            "spike_threshold_gbp": record["spike_threshold_gbp"], "point_forecast_gbp": record["pred_xgb"],
            "top_feature_1": top[0][0], "top_value_1": top[0][1], "top_contribution_1": top[0][2],
            "top_feature_2": top[1][0], "top_value_2": top[1][1], "top_contribution_2": top[1][2],
            "top_feature_3": top[2][0], "top_value_3": top[2][1], "top_contribution_3": top[2][2],
        })
    result = pd.DataFrame(rows)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    result.to_parquet(CHUNKS / f"chunk_{chunk:02d}.parquet", index=False)
    return result


def finalise() -> pd.DataFrame:
    expected = pd.read_parquet(RISK)["date"]
    evidence = pd.concat([pd.read_parquet(path) for path in sorted(CHUNKS.glob("chunk_*.parquet"))], ignore_index=True)
    if evidence["date"].duplicated().any() or set(evidence["date"]) != set(expected):
        raise ValueError("evidence chunks must contain each risk holdout date exactly once")
    evidence.sort_values("date").to_parquet(OUT, index=False)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--finalise", action="store_true")
    args = parser.parse_args()
    if (args.chunk is None) == (not args.finalise):
        raise ValueError("provide exactly one of --chunk or --finalise")
    if args.finalise:
        print(f"saved {len(finalise())} evidence records")
    else:
        print(f"saved evidence chunk {args.chunk}: {len(run_chunk(args.chunk))} days")


if __name__ == "__main__":
    main()
