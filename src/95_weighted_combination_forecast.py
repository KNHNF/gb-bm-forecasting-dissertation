"""Weighted combination forecast, extending 86_combination_forecast.py's
equal-weight result with proper Bates-Granger (1969) inverse-MSE weights,
fitted on a development window and evaluated on a held-out remainder of
the test period, so the weights are never fitted on the same data they
are scored on (would overstate performance).

Bates and Granger (1969): w_i = sigma^-2(i) / sum_j sigma^-2(j), weights
in inverse proportion to each model's historical squared error.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

_spec8 = importlib.util.spec_from_file_location(
    "model_comparison", Path(__file__).parent / "08_model_comparison.py")
mc = importlib.util.module_from_spec(_spec8)
_spec8.loader.exec_module(mc)


def bates_granger_weights(errors: dict) -> dict:
    """errors: {model_name: error_array}. Returns normalised inverse-MSE weights."""
    mse = {k: np.mean(v ** 2) for k, v in errors.items()}
    inv = {k: 1 / v for k, v in mse.items()}
    total = sum(inv.values())
    return {k: v / total for k, v in inv.items()}


def main(horizon: int = 48):
    df = mc.load_common(horizon)
    y = df[mc.TARGET].to_numpy()
    dates = df["settlementDate"]
    split_date = dates.min() + (dates.max() - dates.min()) / 2  # first half = dev, second half = held-out

    dev_mask = (dates <= split_date).to_numpy()
    held_mask = ~dev_mask
    print(f"Development window: {dev_mask.sum():,} rows, {dates[dev_mask].min().date()} to {dates[dev_mask].max().date()}")
    print(f"Held-out window: {held_mask.sum():,} rows, {dates[held_mask].min().date()} to {dates[held_mask].max().date()}")

    preds = {"lear": df["pred_lear"].to_numpy(), "xgb": df["pred_xgb"].to_numpy(), "lstm": df["pred_lstm"].to_numpy()}
    dev_errors = {k: y[dev_mask] - v[dev_mask] for k, v in preds.items()}
    weights = bates_granger_weights(dev_errors)
    print(f"\nBates-Granger weights, fitted on development window only:")
    for k, w in weights.items():
        print(f"  {k}: {w:.4f}")

    weighted_pred = sum(weights[k] * preds[k] for k in preds)
    equal_pred = sum(preds[k] for k in preds) / 3
    xl_pred = (preds["xgb"] + preds["lstm"]) / 2  # 86's combo_xl, the best equal-weight result

    # Held-out-only evaluation, the honest test: weights fitted on dev, scored on held-out only
    rows = []
    for level, y_arr, mask, series in (
        ("per_SP_held_out", y, held_mask, {"weighted": weighted_pred, "equal_all": equal_pred,
                                            "equal_xl": xl_pred, "xgb_alone": preds["xgb"]}),
    ):
        for name, pred in series.items():
            error = y_arr[mask] - pred[mask]
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": mask.sum()})
    metrics = pd.DataFrame(rows)
    print(f"\n--- Held-out-only comparison (weights fitted on dev window, never seen this data) ---")
    print(metrics.to_string(index=False))

    dm_rows = []
    for name, pred in (("equal_all", equal_pred), ("equal_xl", xl_pred), ("xgb_alone", preds["xgb"])):
        dm, p, dbar = mc.lear.diebold_mariano(y[held_mask] - pred[held_mask],
                                               y[held_mask] - weighted_pred[held_mask], h=horizon)
        dm_rows.append({"comparison": f"{name}_vs_weighted", "dm_statistic": dm, "p_value": p,
                        "mean_absolute_loss_difference": dbar, "n": held_mask.sum()})
    dm_df = pd.DataFrame(dm_rows)
    print("\n--- DM test, held-out only, weighted vs each alternative ---")
    print(dm_df.to_string(index=False))

    weights_df = pd.DataFrame([weights])
    weights_df.to_csv(RESULTS / "95_bates_granger_weights.csv", index=False)
    metrics.to_csv(RESULTS / "95_weighted_combination_metrics.csv", index=False)
    dm_df.to_csv(RESULTS / "95_weighted_combination_dm.csv", index=False)
    print(f"\nSaved results to results/95_*.csv")


if __name__ == "__main__":
    main()
