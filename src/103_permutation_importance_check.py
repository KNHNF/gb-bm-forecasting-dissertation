"""Permutation importance, a cross-check against SHAP (src/47) using a
completely different method, item H81 on the vault's candidate list.

Same fixed-model setup as src/47 (one model fit on the final calibration
window, explained on the last 2 years), so the two methods are directly
comparable feature-for-feature, not confounded by a different model or
sample. SHAP measures each feature's average contribution to individual
predictions (an attribution method). Permutation importance instead
measures the actual increase in held-out error when a feature's values
are shuffled (an ablation-by-noise method), a genuinely different
question: "how much does the model rely on this feature's real values
to be accurate," not "how much does this feature move each prediction."
Agreement between the two increases confidence in the ranking; sklearn's
own documentation notes they can disagree, especially under correlated
features, which the report should note honestly if it happens here.

Does not modify or retrain script 06's own rolling-window evaluation.

Inputs:  data/processed/features.parquet
Outputs: results/103_permutation_importance.csv
         results/103_permutation_vs_shap_comparison.csv
         results/103_permutation_notes.md
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).parent.parent
SRC = Path(__file__).parent
RESULTS = ROOT / "results"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lear = _load_module("lear_baseline", "05_lear_baseline.py")
xgb_module = _load_module("xgboost_model", "06_xgboost_model.py")

PROC = ROOT / "data" / "processed"
TARGET = lear.TARGET
HORIZON = 48
CALIB_DAYS = xgb_module.CALIB_DAYS
XGB_PARAMS = xgb_module.XGB_PARAMS
N_REPEATS = 10
RANDOM_STATE = 20260917


def main() -> None:
    df = pd.read_parquet(PROC / "features.parquet")
    features = lear.admissible_features(df, horizon=HORIZON)

    dates = df["settlementDate"].sort_values().unique()
    last_day = dates[-1]
    calib_start = last_day - pd.Timedelta(days=CALIB_DAYS)
    train = df[(df["settlementDate"] >= calib_start) & (df["settlementDate"] < last_day)]
    test_start = dates[-1] - pd.DateOffset(years=2)
    test = df[(df["settlementDate"] > test_start) & df[features + [TARGET]].notna().all(axis=1)]

    x_train, y_train = train[features], train[TARGET]
    x_test, y_test = test[features], test[TARGET]

    model = xgb_module.XGBRegressor(**XGB_PARAMS)
    model.fit(x_train, y_train)

    print(f"Fitted on {len(x_train):,} rows, permutation importance on "
          f"{len(x_test):,} held-out rows, {N_REPEATS} shuffles per feature "
          f"(this takes a few minutes, XGBoost predict is not free x N_REPEATS x n_features)")

    result = permutation_importance(
        model, x_test, y_test,
        n_repeats=N_REPEATS, random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error", n_jobs=-1,
    )

    perm = pd.DataFrame({
        "feature": features,
        "mae_increase_mean": result.importances_mean,
        "mae_increase_std": result.importances_std,
    }).sort_values("mae_increase_mean", ascending=False).reset_index(drop=True)
    perm.to_csv(RESULTS / "103_permutation_importance.csv", index=False)

    shap_path = RESULTS / "47_shap_summary.csv"
    comparison_note = ""
    if shap_path.exists():
        shap_rank = pd.read_csv(shap_path)
        shap_rank["shap_rank"] = shap_rank["mean_abs_shap"].rank(ascending=False).astype(int)
        perm["perm_rank"] = perm["mae_increase_mean"].rank(ascending=False).astype(int)
        comparison = perm.merge(shap_rank[["feature", "shap_rank", "mean_abs_shap"]],
                                 on="feature", how="inner")
        comparison["rank_difference"] = (comparison["perm_rank"] - comparison["shap_rank"]).abs()
        comparison = comparison.sort_values("perm_rank")
        comparison.to_csv(RESULTS / "103_permutation_vs_shap_comparison.csv", index=False)
        spearman = comparison["perm_rank"].corr(comparison["shap_rank"], method="spearman")
        comparison_note = (
            f"\n## Cross-check against SHAP (src/47)\n\n"
            f"Spearman rank correlation between the two methods' feature rankings: "
            f"{spearman:.3f}\n\n"
            f"{comparison[['feature', 'perm_rank', 'shap_rank', 'rank_difference']].to_string(index=False)}\n"
        )
        print(f"\nSpearman rank correlation (permutation vs SHAP): {spearman:.3f}")

    notes = f"""# Permutation importance, h=48 XGBoost

Same fixed-model setup as src/47 (SHAP): one model fit on the final
{CALIB_DAYS}-day calibration window, evaluated on the last 2 years of
held-out data. Measures the increase in MAE when each feature's values
are independently shuffled {N_REPEATS} times, a different method from
SHAP's attribution-based ranking: this measures reliance on a feature's
real values for accuracy, not each feature's average contribution to
individual predictions.

## Ranked by MAE increase when shuffled

{perm[['feature', 'mae_increase_mean', 'mae_increase_std']].to_string(index=False)}

A feature with mae_increase_mean near zero or negative is one the model
does not meaningfully rely on for held-out accuracy, whether or not SHAP
ranks it highly for its per-prediction contribution.
{comparison_note}
"""
    (RESULTS / "103_permutation_notes.md").write_text(notes, encoding="utf-8")
    print(perm.to_string(index=False))
    print(f"\nSaved {RESULTS / '103_permutation_importance.csv'}")
    print(f"Saved {RESULTS / '103_permutation_notes.md'}")


if __name__ == "__main__":
    main()
