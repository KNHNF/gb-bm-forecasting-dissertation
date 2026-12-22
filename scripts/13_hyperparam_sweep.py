"""Bounded XGBoost sensitivity sweep using the existing rolling evaluator."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
KEY = ["settlementDate", "settlementPeriod"]
BASELINE_DAILY_MAE = 3_062_833.0201138426
BASELINE_SP_MAE = 98_803.39695950644
MAX_SP_REGRESSION = 0.01

sys.path.insert(0, str(SRC))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


xgb = load_module("xgb_model", SRC / "06_xgboost_model.py")
comparison = load_module("comparison", SRC / "08_model_comparison.py")


CONFIGS = [
    (450, 6, 0.05),
    (300, 5, 0.05),
    (300, 4, 0.05),
    (300, 7, 0.05),
    (300, 6, 0.03),
    (300, 6, 0.07),
    (600, 4, 0.05),
    (600, 5, 0.05),
    (600, 6, 0.03),
    (600, 6, 0.07),
    (450, 5, 0.03),
    (450, 5, 0.05),
    (450, 7, 0.03),
    (450, 7, 0.05),
    (600, 6, 0.05),
]


def score_common(candidate_path: Path) -> tuple[float, float, int]:
    suffix = "_hyperparam_candidate"
    candidate_path.replace(PROC / f"predictions_xgb_h48{suffix}.parquet")
    try:
        common = comparison.load_common(48, {"xgb": suffix})
        y = common[comparison.TARGET].to_numpy()
        pred = common["pred_xgb"].to_numpy()
        per_sp_mae = float(abs(y - pred).mean())
        daily = common.groupby("settlementDate").agg(
            actual=(comparison.TARGET, "sum"), pred_xgb=("pred_xgb", "sum")
        )
        per_day_mae = float(abs(daily["actual"] - daily["pred_xgb"]).mean())
        return per_day_mae, per_sp_mae, len(common)
    finally:
        (PROC / f"predictions_xgb_h48{suffix}.parquet").unlink(missing_ok=True)


def run(hours: float) -> None:
    output = RESULTS / "13_hyperparam_sweep.csv"
    deadline = time.monotonic() + hours * 3600
    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    features = xgb.lear.admissible_features(df, 48)
    rows = []

    for index, (n_estimators, max_depth, learning_rate) in enumerate(CONFIGS, start=1):
        if time.monotonic() >= deadline:
            break
        xgb.XGB_PARAMS = {
            **xgb.XGB_PARAMS,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        }
        started = time.monotonic()
        print(f"\nCandidate {index}/{len(CONFIGS)}: {xgb.XGB_PARAMS}", flush=True)
        preds = xgb.run_xgb(df, features, horizon=48)
        preds = xgb.lear.add_benchmarks(preds, df)
        temporary = PROC / "predictions_xgb_h48_hyperparam_candidate.parquet"
        preds.to_parquet(temporary, index=False)
        per_day_mae, per_sp_mae, common_n = score_common(temporary)
        keep = (per_day_mae < BASELINE_DAILY_MAE and
                per_sp_mae <= BASELINE_SP_MAE * (1 + MAX_SP_REGRESSION))
        rows.append({
            "candidate": index,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "per_day_MAE_GBP": per_day_mae,
            "per_SP_MAE_GBP": per_sp_mae,
            "common_sample_SP": common_n,
            "daily_baseline_MAE_GBP": BASELINE_DAILY_MAE,
            "per_SP_baseline_MAE_GBP": BASELINE_SP_MAE,
            "per_SP_regression_limit_GBP": BASELINE_SP_MAE * (1 + MAX_SP_REGRESSION),
            "keep": keep,
            "elapsed_minutes": (time.monotonic() - started) / 60,
        })
        pd.DataFrame(rows).to_csv(output, index=False)
        print(f"Candidate {index}: per-day MAE={per_day_mae:,.2f}; "
              f"per-SP MAE={per_sp_mae:,.2f}; keep={keep}", flush=True)

    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"\nSaved {output}")
    print(f"Candidates completed: {len(rows)}/{len(CONFIGS)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=3.0)
    args = parser.parse_args()
    run(args.hours)
