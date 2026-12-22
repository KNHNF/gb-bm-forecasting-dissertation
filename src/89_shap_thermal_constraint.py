"""SHAP feature-importance check on the thermal-constraint sensitivity
(src/88), fitting one fixed model on the final calibration window, same
approximation approach as src/47_shap_analysis.py. Answers whether the
model is actually using the lagged thermal-constraint feature at all,
not just whether it correlates with the target, following the DM test
finding no significant benefit (results/88_thermal_h48_full_dm.csv).
"""

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

TC_FEATURES = ["thermal_constraint_cost_lag1d", "thermal_constraint_cost_lag7d"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    df = pd.read_parquet(PROC / "features_sensitivity_thermal_constraint.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    baseline_features = lear.admissible_features(df.drop(columns=TC_FEATURES), 48)
    features = baseline_features + TC_FEATURES
    df = df.dropna(subset=features + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]).reset_index(drop=True)

    last_day = df["settlementDate"].max()
    calib_start = last_day - pd.Timedelta(days=lear.CALIB_DAYS)
    train = df[(df.settlementDate >= calib_start) & (df.settlementDate < last_day)]
    print(f"Fitting one fixed model on {len(train):,} rows, "
          f"{calib_start.date()} to {last_day.date()}")

    model = XGBRegressor(**xgb.XGB_PARAMS)
    model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(train[features])
    mean_abs = np.abs(shap_values).mean(axis=0)
    summary = pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False).reset_index(drop=True)
    summary["rank"] = summary.index + 1
    summary.to_csv(RESULTS / "89_shap_thermal_summary.csv", index=False)
    print(summary.to_string(index=False))

    tc_rank = summary[summary["feature"].isin(TC_FEATURES)]
    print(f"\nThermal-constraint feature ranks out of {len(features)} total features:")
    print(tc_rank.to_string(index=False))

    plt.figure()
    shap.summary_plot(shap_values, train[features], show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(RESULTS / "89_shap_thermal_summary.png", dpi=200)
    print(f"\nSaved {RESULTS / '89_shap_thermal_summary.png'}")


if __name__ == "__main__":
    main()
