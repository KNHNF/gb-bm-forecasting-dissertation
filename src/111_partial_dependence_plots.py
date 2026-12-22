"""Partial dependence plots for the top features (item H82 on the
vault's candidate list), a third method alongside SHAP (src/47) and
permutation importance (src/103) on the SAME fixed model, so all three
are directly comparable.

SHAP and permutation importance both answer "how much does this feature
matter." Partial dependence answers a different question: "in which
DIRECTION and shape does the model's prediction change as this feature's
value changes," holding the rest fixed (averaged over the data
distribution). This is the one of the three that can actually be
plotted as a curve/shape, not just a ranked bar.

Plots the top 6 features by src/103's permutation-importance ranking
(reusing that ranking rather than re-deriving it, since the two importance
methods agreed closely, Spearman 0.923).

Does not modify or retrain script 06's own rolling-window evaluation.

Inputs:  data/processed/features.parquet, results/103_permutation_importance.csv
Outputs: results/111_partial_dependence.png
         results/111_partial_dependence_notes.md
"""

import importlib.util
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay

ROOT = Path(__file__).parent.parent
SRC = Path(__file__).parent
RESULTS = ROOT / "results"
PROC = ROOT / "data" / "processed"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lear = _load_module("lear_baseline", "05_lear_baseline.py")
xgb_module = _load_module("xgboost_model", "06_xgboost_model.py")

TARGET = lear.TARGET
HORIZON = 48
CALIB_DAYS = xgb_module.CALIB_DAYS
XGB_PARAMS = xgb_module.XGB_PARAMS
N_TOP_FEATURES = 6

HUMAN_LABELS = {
    "approx_cost_gbp_lag48": "Cost, previous day (GBP)",
    "demand_mw_lag48": "Demand, previous day (MW)",
    "wind_mw_lag48": "Wind generation, previous day (MW)",
    "netImbalanceVolume_lag48": "Net imbalance volume, previous day (MWh)",
    "systemBuyPrice_lag48": "System buy price, previous day (GBP/MWh)",
    "systemSellPrice_lag48": "System sell price, previous day (GBP/MWh)",
    "month": "Month",
    "day_of_week": "Day of week",
    "hour": "Hour of day",
    "half_hour": "Half-hour of day",
    "season": "Season",
    "is_weekend": "Is weekend",
}


def main() -> None:
    df = pd.read_parquet(PROC / "features.parquet")
    features = lear.admissible_features(df, horizon=HORIZON)

    dates = df["settlementDate"].sort_values().unique()
    last_day = dates[-1]
    calib_start = last_day - pd.Timedelta(days=CALIB_DAYS)
    train = df[(df["settlementDate"] >= calib_start) & (df["settlementDate"] < last_day)]
    test_start = dates[-1] - pd.DateOffset(years=2)
    test = df[(df["settlementDate"] > test_start) & df[features + [TARGET]].notna().all(axis=1)]

    x_train, y_train = train[features].astype(float), train[TARGET]
    x_test = test[features].astype(float)

    model = xgb_module.XGBRegressor(**XGB_PARAMS)
    model.fit(x_train, y_train)

    perm_path = RESULTS / "103_permutation_importance.csv"
    perm_rank = pd.read_csv(perm_path)
    top_features = perm_rank.sort_values("mae_increase_mean", ascending=False)["feature"].head(N_TOP_FEATURES).tolist()
    print(f"Top {N_TOP_FEATURES} features by permutation importance: {top_features}")

    fig, ax = plt.subplots(figsize=(14, 8))
    display = PartialDependenceDisplay.from_estimator(
        model, x_test, top_features, feature_names=features, ax=ax, n_cols=3,
    )
    # Library default titles/x-labels are raw column names; relabel for a
    # human reader, per the report-figures skill (never ship raw
    # identifiers as reader-facing labels).
    for feature_name, axis in zip(top_features, display.axes_.ravel()):
        label = HUMAN_LABELS.get(feature_name, feature_name)
        axis.set_xlabel(label)
        axis.set_title("")
    fig.suptitle("Partial dependence: predicted cost vs. each feature's value\n"
                  "(top 6 features by permutation importance, h=48 XGBoost)")
    plt.tight_layout()
    plt.savefig(RESULTS / "111_partial_dependence.png", dpi=150)
    plt.close()

    notes = f"""# Partial dependence, top {N_TOP_FEATURES} features, h=48 XGBoost

Same fixed-model setup as src/47 (SHAP) and src/103 (permutation
importance): one model fit on the final {CALIB_DAYS}-day calibration
window, evaluated on the last 2 years of held-out data. All three
methods are directly comparable feature-for-feature.

Features shown (ranked by src/103's permutation importance):
{chr(10).join(f'- {f}' for f in top_features)}

## Reading this

SHAP and permutation importance both rank HOW MUCH a feature matters.
Partial dependence shows the DIRECTION and SHAPE of that relationship:
does the predicted cost rise, fall, or have a nonlinear/threshold
relationship with each feature's value, holding the rest of the model
fixed and averaging over the data distribution. A monotonic curve
matching economic intuition (e.g. cost rising with the feature) is a
different, complementary form of validation from a high importance
score alone, a feature can be "important" (moves predictions a lot)
while doing so in a direction or shape that either confirms or
contradicts the mechanism the report claims for it.
"""
    (RESULTS / "111_partial_dependence_notes.md").write_text(notes, encoding="utf-8")
    print(f"Saved {RESULTS / '111_partial_dependence.png'}")
    print(f"Saved {RESULTS / '111_partial_dependence_notes.md'}")


if __name__ == "__main__":
    main()
