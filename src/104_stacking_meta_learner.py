"""Stacking meta-learner (item G62 on the vault's candidate list),
extending 86's equal-weight and 95's Bates-Granger weighted combination
with a more flexible method: a linear meta-learner (Ridge) fitted on the
three models' predictions themselves, rather than fixed inverse-MSE
weights. Same honest dev/held-out split discipline as src/95: the
meta-learner is fit ONLY on the development window and scored ONLY on
the held-out window it never saw, so this is not overfitting to the
test period the way an in-sample stacking fit would.

Ridge (not plain OLS) because the three base predictions are highly
correlated with each other and with the target, an ill-conditioned
regression without regularisation; Ridge's L2 penalty keeps the learned
weights stable. Intercept included, unlike 95's constrained
sum-to-one Bates-Granger weights, so this is a genuinely different
functional form, not just a reparameterisation of the same average.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

_spec8 = importlib.util.spec_from_file_location(
    "model_comparison", Path(__file__).parent / "08_model_comparison.py")
mc = importlib.util.module_from_spec(_spec8)
_spec8.loader.exec_module(mc)


def main(horizon: int = 48):
    df = mc.load_common(horizon)
    y = df[mc.TARGET].to_numpy()
    dates = df["settlementDate"]
    split_date = dates.min() + (dates.max() - dates.min()) / 2

    dev_mask = (dates <= split_date).to_numpy()
    held_mask = ~dev_mask
    print(f"Development window: {dev_mask.sum():,} rows, {dates[dev_mask].min().date()} to {dates[dev_mask].max().date()}")
    print(f"Held-out window: {held_mask.sum():,} rows, {dates[held_mask].min().date()} to {dates[held_mask].max().date()}")

    preds = {"lear": df["pred_lear"].to_numpy(), "xgb": df["pred_xgb"].to_numpy(), "lstm": df["pred_lstm"].to_numpy()}
    X = np.column_stack([preds["lear"], preds["xgb"], preds["lstm"]])

    meta = RidgeCV(alphas=np.logspace(-2, 4, 25))
    meta.fit(X[dev_mask], y[dev_mask])
    print(f"\nRidge meta-learner, fitted on development window only:")
    print(f"  coefficients (lear, xgb, lstm): {meta.coef_}")
    print(f"  intercept: {meta.intercept_:.2f}")
    print(f"  chosen alpha: {meta.alpha_:.4f}")

    stack_pred = meta.predict(X)
    equal_pred = sum(preds[k] for k in preds) / 3
    xl_pred = (preds["xgb"] + preds["lstm"]) / 2

    rows = []
    for name, pred in (("stacked", stack_pred), ("equal_all", equal_pred),
                        ("equal_xl", xl_pred), ("xgb_alone", preds["xgb"])):
        error = y[held_mask] - pred[held_mask]
        rows.append({"level": "per_SP_held_out", "model": name,
                     "MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error ** 2)),
                     "n": held_mask.sum()})
    metrics = pd.DataFrame(rows)
    print(f"\n--- Held-out-only comparison (meta-learner fitted on dev window, never seen this data) ---")
    print(metrics.to_string(index=False))

    dm_rows = []
    for name, pred in (("equal_all", equal_pred), ("equal_xl", xl_pred), ("xgb_alone", preds["xgb"])):
        dm, p, dbar = mc.lear.diebold_mariano(y[held_mask] - pred[held_mask],
                                               y[held_mask] - stack_pred[held_mask], h=horizon)
        dm_rows.append({"comparison": f"{name}_vs_stacked", "dm_statistic": dm, "p_value": p,
                        "mean_absolute_loss_difference": dbar, "n": held_mask.sum()})
    dm_df = pd.DataFrame(dm_rows)
    print("\n--- DM test, held-out only, stacked vs each alternative ---")
    print(dm_df.to_string(index=False))

    coef_df = pd.DataFrame([{"lear": meta.coef_[0], "xgb": meta.coef_[1], "lstm": meta.coef_[2],
                              "intercept": meta.intercept_, "alpha": meta.alpha_}])
    coef_df.to_csv(RESULTS / "104_stacking_coefficients.csv", index=False)
    metrics.to_csv(RESULTS / "104_stacking_metrics.csv", index=False)
    dm_df.to_csv(RESULTS / "104_stacking_dm.csv", index=False)
    print(f"\nSaved results to results/104_*.csv")


if __name__ == "__main__":
    main()
