"""Fixed-configuration h=48 XGBoost feature-group ablation."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SRC = Path(__file__).parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HORIZON = 48


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lear = load_module("lear_baseline", "05_lear_baseline.py")
xgb = load_module("xgboost_model", "06_xgboost_model.py")
comparison = load_module("model_comparison", "08_model_comparison.py")


def feature_groups(features: list[str]) -> dict[str, list[str]]:
    groups = {
        "lagged_market_and_cost": [
            "netImbalanceVolume_lag48",
            "systemBuyPrice_lag48",
            "systemSellPrice_lag48",
            "approx_cost_gbp_lag48",
        ],
        "lagged_demand": ["demand_mw_lag48"],
        "lagged_wind": ["wind_mw_lag48"],
        "calendar": lear.CALENDAR_FEATURES,
    }
    grouped = [feature for group in groups.values() for feature in group]
    if set(grouped) != set(features) or len(grouped) != len(features):
        raise ValueError("Feature groups do not exactly match the h=48 admissible set.")
    return groups


def metric_values(metrics: pd.DataFrame, level: str) -> dict[str, float]:
    row = metrics[(metrics["level"] == level) & (metrics["model"] == "xgb")].iloc[0]
    return {"mae": float(row["MAE"]), "rmse": float(row["RMSE"]), "rmae": float(row["rMAE_vs_naive_lag48"])}


def main() -> None:
    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    features = lear.admissible_features(df, HORIZON)
    groups = feature_groups(features)

    common = comparison.load_common(HORIZON)
    common_keys = common[["settlementDate", "settlementPeriod"]]
    baseline_preds = pd.read_parquet(PROC / "predictions_xgb_h48.parquet")
    baseline_preds = baseline_preds.merge(common_keys, on=["settlementDate", "settlementPeriod"], how="inner")
    baseline_metrics, _ = lear.evaluate(
        baseline_preds, HORIZON, model_name="xgb", pred_col="pred_xgb")
    baseline_sp = metric_values(baseline_metrics, "per_SP")
    baseline_day = metric_values(baseline_metrics, "per_day")
    if len(baseline_preds) != len(common_keys):
        raise ValueError("Baseline XGBoost predictions do not cover script 08's common sample.")

    shap = pd.read_csv(RESULTS / "47_shap_summary.csv").set_index("feature")
    rows = []
    for group_name, removed in groups.items():
        retained = [feature for feature in features if feature not in removed]
        print(f"\nAblating {group_name}: removing {len(removed)} feature(s)")
        preds = xgb.run_xgb(df, retained, HORIZON)
        preds = lear.add_benchmarks(preds, df)
        preds = preds.merge(common_keys, on=["settlementDate", "settlementPeriod"], how="inner")
        if len(preds) != len(common_keys):
            raise ValueError(f"{group_name} did not produce script 08's common sample.")
        metrics, _ = lear.evaluate(preds, HORIZON, model_name="xgb", pred_col="pred_xgb")
        ablated_sp = metric_values(metrics, "per_SP")
        ablated_day = metric_values(metrics, "per_day")
        rows.append({
            "group": group_name,
            "removed_features": ";".join(removed),
            "feature_count_removed": len(removed),
            "shap_mean_abs_sum": float(shap.loc[removed, "mean_abs_shap"].sum()),
            "baseline_sp_mae": baseline_sp["mae"],
            "ablated_sp_mae": ablated_sp["mae"],
            "ablated_sp_rmse": ablated_sp["rmse"],
            "ablated_sp_rmae_vs_lag48": ablated_sp["rmae"],
            "sp_mae_increase_pct": 100 * (ablated_sp["mae"] / baseline_sp["mae"] - 1),
            "sp_rmae_cost_pp": 100 * (ablated_sp["rmae"] - baseline_sp["rmae"]),
            "baseline_daily_mae": baseline_day["mae"],
            "ablated_daily_mae": ablated_day["mae"],
            "ablated_daily_rmse": ablated_day["rmse"],
            "ablated_daily_rmae_vs_lag48": ablated_day["rmae"],
            "daily_mae_increase_pct": 100 * (ablated_day["mae"] / baseline_day["mae"] - 1),
            "daily_rmae_cost_pp": 100 * (ablated_day["rmae"] - baseline_day["rmae"]),
        })

    result = pd.DataFrame(rows)
    if len(result) != len(groups) or not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Ablation output is incomplete or contains non-finite metrics.")
    result.to_csv(RESULTS / "48_feature_group_ablation.csv", index=False)

    most_important = result.loc[result["daily_mae_increase_pct"].idxmax()]
    shap_leader = result.loc[result["shap_mean_abs_sum"].idxmax()]
    consistency = "consistent" if most_important["group"] == shap_leader["group"] else "not consistent"
    summary = (
        f"Removing {most_important['group']} produced the largest daily-MAE change: "
        f"{most_important['daily_mae_increase_pct']:.2f}% relative to the fixed XGBoost baseline. "
        f"The largest summed mean absolute SHAP value belongs to {shap_leader['group']}, so the ablation result is "
        f"{consistency} with the fixed-model SHAP ranking. This comparison measures accuracy change from removing one "
        f"predefined group at a time on the fixed h=48 holdout; it does not establish causality or feature substitutability."
    )
    (RESULTS / "48_feature_group_ablation_summary.md").write_text(summary + "\n", encoding="utf-8")
    print("\n--- Feature-group ablation ---")
    print(result.to_string(index=False))
    print(f"\nSaved {RESULTS / '48_feature_group_ablation.csv'}")
    print(f"Saved {RESULTS / '48_feature_group_ablation_summary.md'}")


if __name__ == "__main__":
    main()
