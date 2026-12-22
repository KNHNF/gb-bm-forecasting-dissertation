"""SHAP feature-importance analysis for the h=48 XGBoost model.

Does not modify or retrain script 06's own rolling-window evaluation, and
its reported metrics are unaffected. Script 06 refits a fresh model every
test day on a rolling calibration window, so there is no single "the model"
object to explain. This script fits ONE model, using script 06's own
XGB_PARAMS and script 05's own admissible_features(), on the same final
calibration window script 06's last rolling iteration would have used, then
explains that one model's predictions across the whole test period with
SHAP. This is a fixed-model approximation for explainability, not a
replacement for or a change to the rolling-window evaluation.

Answers a real Council of Five gap: whether the availability-derived
features actually pull weight in the headline forecast, addressed directly
by the SHAP summary rather than asserted.

Inputs:  data/processed/features.parquet
Outputs: results/47_shap_summary.csv (mean |SHAP value| per feature, ranked)
         results/47_shap_summary.png (SHAP summary plot)
         results/47_shap_notes.md
"""

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
SRC = Path(__file__).parent


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lear = _load_module("lear_baseline", "05_lear_baseline.py")
xgb_module = _load_module("xgboost_model", "06_xgboost_model.py")

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TARGET = lear.TARGET
HORIZON = 48
CALIB_DAYS = xgb_module.CALIB_DAYS
XGB_PARAMS = xgb_module.XGB_PARAMS


def main() -> None:
    df = pd.read_parquet(PROC / "features.parquet")
    features = lear.admissible_features(df, horizon=HORIZON)

    dates = df["settlementDate"].sort_values().unique()
    last_day = dates[-1]
    calib_start = last_day - pd.Timedelta(days=CALIB_DAYS)
    train = df[(df["settlementDate"] >= calib_start) & (df["settlementDate"] < last_day)]
    test_start = dates[-1] - pd.DateOffset(years=2)
    test = df[(df["settlementDate"] > test_start) & df[features + [TARGET]].notna().all(axis=1)]

    x_train = train[features]
    y_train = train[TARGET]
    x_test = test[features]

    model = xgb_module.XGBRegressor(**XGB_PARAMS)
    model.fit(x_train, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_test)

    importance = (
        pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(RESULTS / "47_shap_summary.csv", index=False)

    availability_features = [f for f in features if "avail" in f.lower() or "fou2t14d" in f.lower()]
    availability_rank = importance[importance["feature"].isin(availability_features)]

    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, x_test, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(RESULTS / "47_shap_summary.png", dpi=150)
    plt.close()

    top10 = importance.head(10).to_string(index=False)
    avail_note = (
        availability_rank.to_string(index=False)
        if not availability_rank.empty
        else "No availability-derived feature is in the admissible feature set for this run."
    )
    notes = f"""# SHAP feature importance, h=48 XGBoost

Fixed-model approximation, see module docstring: one model fit on the final
{CALIB_DAYS}-day calibration window, explained with SHAP TreeExplainer
across the last 2 years of the feature table. Does not change or retrain
script 06's own rolling-window evaluation.

## Top 10 features by mean |SHAP value|

{top10}

## Availability-derived features (Council of Five gap check)

{avail_note}

## Reading this

Mean |SHAP value| ranks features by average impact on the model's output,
not by whether that impact is desirable. A feature ranking high does not
mean the model is right to rely on it this heavily, that judgement is the
report's, not this script's.
"""
    (RESULTS / "47_shap_notes.md").write_text(notes, encoding="utf-8")
    print(importance.head(15).to_string(index=False))
    print(f"\nSaved {RESULTS / '47_shap_summary.csv'}")
    print(f"Saved {RESULTS / '47_shap_summary.png'}")
    print(f"Saved {RESULTS / '47_shap_notes.md'}")


if __name__ == "__main__":
    main()
