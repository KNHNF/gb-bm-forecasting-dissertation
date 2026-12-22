"""Simple combination forecast (equal-weight average of LEAR, XGBoost,
LSTM), a well-established EPF technique (Bates and Granger 1969: combined
forecasts often beat any individual constituent) never tried in this
pipeline. Zero marginal training cost: reuses 08_model_comparison.py's
existing common-sample predictions, no retraining.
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


def main(horizon: int = 48):
    df = mc.load_common(horizon)
    y = df[mc.TARGET].to_numpy()
    lear, xgb, lstm = df["pred_lear"].to_numpy(), df["pred_xgb"].to_numpy(), df["pred_lstm"].to_numpy()
    combo_all = (lear + xgb + lstm) / 3
    combo_xl = (xgb + lstm) / 2  # the two strongest models, per earlier per-SP MAE

    daily = df.groupby("settlementDate").agg(
        actual=(mc.TARGET, "sum"), lear=("pred_lear", "sum"),
        xgb=("pred_xgb", "sum"), lstm=("pred_lstm", "sum")).reset_index()
    daily["combo_all"] = (daily.lear + daily.xgb + daily.lstm) / 3
    daily["combo_xl"] = (daily.xgb + daily.lstm) / 2

    rows = []
    for level, actual_arr, series in (
        ("per_SP", y, {"lear": lear, "xgb": xgb, "lstm": lstm, "combo_all": combo_all, "combo_xl": combo_xl}),
        ("per_day", daily["actual"].to_numpy(), {k: daily[k].to_numpy() for k in
            ["lear", "xgb", "lstm", "combo_all", "combo_xl"]}),
    ):
        for name, pred in series.items():
            error = actual_arr - pred
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2))})
    metrics = pd.DataFrame(rows)

    dm_rows = []
    for level, actual_arr, best_single, best_single_name, combo, combo_name, nw in (
        ("per_SP", y, xgb, "xgb", combo_all, "combo_all", horizon),
        ("per_SP", y, xgb, "xgb", combo_xl, "combo_xl", horizon),
        ("per_day", daily["actual"].to_numpy(), daily["xgb"].to_numpy(), "xgb",
         daily["combo_all"].to_numpy(), "combo_all", 1),
        ("per_day", daily["actual"].to_numpy(), daily["xgb"].to_numpy(), "xgb",
         daily["combo_xl"].to_numpy(), "combo_xl", 1),
    ):
        dm, p, dbar = mc.lear.diebold_mariano(actual_arr - best_single, actual_arr - combo, h=nw)
        dm_rows.append({"level": level, "comparison": f"{best_single_name}_vs_{combo_name}",
                         "dm_statistic": dm, "p_value": p, "mean_absolute_loss_difference": dbar,
                         "newey_west_horizon": nw})
    dm_df = pd.DataFrame(dm_rows)

    metrics.to_csv(RESULTS / "86_combination_forecast_metrics.csv", index=False)
    dm_df.to_csv(RESULTS / "86_combination_forecast_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print()
    print(dm_df.to_string(index=False))


if __name__ == "__main__":
    main()
