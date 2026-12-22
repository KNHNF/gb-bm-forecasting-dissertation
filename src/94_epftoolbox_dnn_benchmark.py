"""Side benchmark: epftoolbox's own canonical reference DNN model,
unmodified, against this dissertation's hourly-aggregated GB BM cost
(src/93_prepare_epftoolbox_hourly.py). Explicitly NOT the headline h=48
(30-minute) task: their DNN is hourly-only, this changes the resolution
of the problem. Stated as a side study, not a replacement for the
dissertation's own model comparison.

Reduced from their defaults for computational feasibility, stated
honestly rather than hidden: max_evals=15 (their default is 1500),
calibration_window=1 year (their default is 4), and the forecast loop
runs over the final 30 days of the sample rather than a full 2-year test
window (each day requires a full recalibration/retrain in their design).

Outputs:
  results/94_epftoolbox_dnn_metrics.csv
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from epftoolbox.data import read_data
from epftoolbox.models import DNN, hyperparameter_optimizer

ROOT = Path(__file__).parent.parent
EPF_DATASETS = ROOT / "tools" / "epftoolbox_datasets"
EPF_HYPERPARAMS = ROOT / "tools" / "epftoolbox_hyperparams"
EPF_HYPERPARAMS.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"

MAX_EVALS = 15          # reduced from their default 1500
CALIBRATION_WINDOW = 1  # years, reduced from their default 4
N_TEST_DAYS = 30        # reduced from a full 2-year test window
DATASET = "GB_BM"


def main():
    print("=== Step 1: hyperparameter search (reduced) ===")
    t0 = time.time()
    hyperparameter_optimizer(
        path_datasets_folder=str(EPF_DATASETS),
        path_hyperparameters_folder=str(EPF_HYPERPARAMS),
        new_hyperopt=1,
        max_evals=MAX_EVALS,
        nlayers=2,
        dataset=DATASET,
        years_test=2,
        calibration_window=CALIBRATION_WINDOW,
        shuffle_train=1,
        data_augmentation=0,
        experiment_id="gbbm_reduced",
    )
    print(f"Hyperparameter search took {(time.time() - t0) / 60:.1f} min")

    print("\n=== Step 2: load data, forecast final test days ===")
    df_train, df_test = read_data(
        path=str(EPF_DATASETS), dataset=DATASET, years_test=2)
    test_dates = df_test.index.normalize().unique()[-N_TEST_DAYS:]

    model = DNN(
        experiment_id="gbbm_reduced",
        path_hyperparameter_folder=str(EPF_HYPERPARAMS),
        nlayers=2,
        dataset=DATASET,
        calibration_window=CALIBRATION_WINDOW,
    )

    full = pd.concat([df_train, df_test])
    forecasts = []
    t1 = time.time()
    for i, day in enumerate(test_dates, start=1):
        pred = model.recalibrate_and_forecast_next_day(df=full, next_day_date=day)
        actual = full.loc[full.index.normalize() == day, "Price"].to_numpy()
        forecasts.append(pd.DataFrame({"date": day, "hour": range(len(pred)),
                                        "actual": actual[:len(pred)], "pred_dnn": pred}))
        print(f"  {i}/{len(test_dates)} days, ~{(time.time()-t1)/i*(len(test_dates)-i)/60:.0f} min left", flush=True)

    out = pd.concat(forecasts, ignore_index=True)
    error = out["actual"] - out["pred_dnn"]
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    print(f"\nDNN (epftoolbox reference, hourly, reduced hyperparams/test window): "
          f"MAE={mae:,.0f}  RMSE={rmse:,.0f}  n={len(out)}")

    out.to_csv(RESULTS / "94_epftoolbox_dnn_predictions.csv", index=False)
    pd.DataFrame([{"MAE": mae, "RMSE": rmse, "n": len(out),
                   "max_evals": MAX_EVALS, "calibration_window_years": CALIBRATION_WINDOW,
                   "n_test_days": N_TEST_DAYS}]).to_csv(
        RESULTS / "94_epftoolbox_dnn_metrics.csv", index=False)
    print(f"Saved {RESULTS / '94_epftoolbox_dnn_metrics.csv'}")


if __name__ == "__main__":
    main()
