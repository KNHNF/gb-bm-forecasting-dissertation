"""Fixed-fit SHAP explanation for the wind-enhanced h=48 point forecast.

This fits one explanatory model on the 730 days before development validation
starts and explains its validation-period predictions. It is not a substitute
for the rolling point-forecast evaluation.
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
RESULTS = ROOT / "results"
MAX_EXPLAIN_ROWS = 2_000


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def explanatory_frames():
    """Return fixed pre-validation training and validation explanation frames."""
    sensitivity = load_module("127_ex_ante_wind_demand_h48_sensitivity.py", "sensitivity")
    lear = load_module("05_lear_baseline.py", "lear_baseline")
    contract = load_module("126_operator_support_contract.py", "contract")
    data = sensitivity.load_matched_data(lear, contract)
    features = lear.admissible_features(data, horizon=48) + ["wind_forecast_mean_mw"]
    dates = pd.DatetimeIndex(data["settlementDate"].unique()).sort_values()
    validation_dates = contract.split_dates(dates, "validation")
    validation_start = validation_dates.min()
    train_start = validation_start - pd.Timedelta(days=contract.CALIBRATION_DAYS)
    train = data[(data["settlementDate"] >= train_start) & (data["settlementDate"] < validation_start)]
    explain = data[data["settlementDate"].isin(validation_dates)]
    if train.empty or explain.empty:
        raise ValueError("No rows available for the explanatory fit.")
    return train, explain, features, lear.TARGET


def main() -> None:
    train, explain, features, target = explanatory_frames()
    xgb = load_module("06_xgboost_model.py", "xgb")
    model = xgb.XGBRegressor(**xgb.XGB_PARAMS)
    model.fit(train[features].to_numpy(), train[target].to_numpy())
    sample = explain.sample(min(MAX_EXPLAIN_ROWS, len(explain)), random_state=42)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sample[features])
    importance = pd.DataFrame({
        "feature": features, "mean_abs_shap": np.abs(values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance.to_csv(RESULTS / "132_wind_shap_h48_summary.csv", index=False)

    plt.figure(figsize=(9, 7))
    shap.summary_plot(values, sample[features], show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(RESULTS / "132_wind_shap_h48_summary.png", dpi=150)
    plt.close()
    notes = (
        "# Wind-enhanced h=48 SHAP explanation\n\n"
        f"One fixed XGBoost explanatory model was fitted on {len(train):,} settlement periods "
        "before the development-validation period. SHAP values explain its predictions for a "
        f"fixed random sample of {len(sample):,} validation settlement periods. This is an "
        "explanation aid, not rolling-evaluation evidence and not a causal result.\n\n"
        "## Feature ranking\n\n"
        f"{importance.to_string(index=False)}\n"
    )
    (RESULTS / "132_wind_shap_h48_notes.md").write_text(notes, encoding="utf-8")
    print(importance.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
