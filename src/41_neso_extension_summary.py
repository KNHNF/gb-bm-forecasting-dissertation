"""Create a sample-safe summary of separate NESO extension experiments."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    fixed = pd.read_csv(RESULTS / "19_neso_daily_model_metrics.csv")
    constraint = pd.read_csv(RESULTS / "39_neso_constraint_sensitivity_comparison.csv").iloc[0]
    embedded = pd.read_csv(RESULTS / "26_neso_embedded_sensitivity_comparison.csv").iloc[0]
    ensemble = pd.read_csv(RESULTS / "27_neso_adaptive_ensemble_comparison.csv").iloc[0]
    rows = [
        {"experiment": "Fixed daily NESO baseline", "sample_days": 365, "result": "XGBoost point forecast", "mae_gbp": fixed.loc[fixed.model == "xgb_daily", "MAE"].iloc[0], "rmse_gbp": fixed.loc[fixed.model == "xgb_daily", "RMSE"].iloc[0], "mae_change_gbp": 0.0, "dm_p_value": None, "status": "fixed reference"},
        {"experiment": "Embedded wind and solar sensitivity", "sample_days": 332, "result": "Embedded features versus baseline", "mae_gbp": embedded.embedded_mae_gbp, "rmse_gbp": embedded.embedded_rmse_gbp, "mae_change_gbp": embedded.mean_absolute_loss_difference_gbp, "dm_p_value": embedded.p_value, "status": "inconclusive"},
        {"experiment": "Adaptive ensemble sensitivity", "sample_days": 332, "result": "Ensemble versus embedded XGBoost", "mae_gbp": 2244778.809369202, "rmse_gbp": 3049065.254547759, "mae_change_gbp": ensemble.mean_absolute_loss_difference_gbp, "dm_p_value": ensemble.p_value, "status": "inconclusive"},
        {"experiment": "Day-ahead constraint-flow sensitivity", "sample_days": 363, "result": "Constraint features versus baseline", "mae_gbp": constraint.constraint_mae_gbp, "rmse_gbp": constraint.constraint_rmse_gbp, "mae_change_gbp": constraint.mean_absolute_loss_difference_gbp, "dm_p_value": constraint.p_value, "status": "statistically supported"},
    ]
    pd.DataFrame(rows).to_csv(RESULTS / "41_neso_extension_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:,.4g}"))


if __name__ == "__main__":
    main()
