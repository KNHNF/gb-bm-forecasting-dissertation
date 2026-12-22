"""Bootstrap confidence intervals on MAE for the headline model comparison,
per the 16 Sept candidate list item H84. DM tests already give a p-value
for pairwise differences; this gives an interval on each model's own MAE,
a different and complementary piece of evidence, using predictions already
on disk, no retraining.

Block bootstrap (not i.i.d.), matching 71_regime_break_test.py's own
justification: daily forecast error has short-run autocorrelation, an
i.i.d. resample would understate the true interval width.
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

N_BOOTSTRAP = 2000
BLOCK_LEN = 14
RNG_SEED = 20260916


def block_bootstrap_mae(errors: np.ndarray, n_boot: int, block_len: int,
                         rng: np.random.Generator) -> np.ndarray:
    n = len(errors)
    n_blocks = int(np.ceil(n / block_len))
    maes = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        resampled = np.concatenate(
            [np.take(errors, np.arange(s, s + block_len) % n) for s in starts]
        )[:n]
        maes[i] = np.mean(np.abs(resampled))
    return maes


def main(horizon: int = 48):
    df = mc.load_common(horizon)
    y = df[mc.TARGET].to_numpy()
    daily = df.groupby("settlementDate").agg(
        actual=(mc.TARGET, "sum"), lear=("pred_lear", "sum"),
        xgb=("pred_xgb", "sum"), lstm=("pred_lstm", "sum")).reset_index()

    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for level, actual_arr, series in (
        ("per_SP", y, {"lear": df["pred_lear"].to_numpy(), "xgb": df["pred_xgb"].to_numpy(),
                       "lstm": df["pred_lstm"].to_numpy()}),
        ("per_day", daily["actual"].to_numpy(), {"lear": daily["lear"].to_numpy(),
                       "xgb": daily["xgb"].to_numpy(), "lstm": daily["lstm"].to_numpy()}),
    ):
        for name, pred in series.items():
            errors = actual_arr - pred
            point_mae = np.mean(np.abs(errors))
            boot_maes = block_bootstrap_mae(errors, N_BOOTSTRAP, BLOCK_LEN, rng)
            lo, hi = np.percentile(boot_maes, [2.5, 97.5])
            rows.append({"level": level, "model": name, "point_MAE": point_mae,
                         "ci_lower_2.5pct": lo, "ci_upper_97.5pct": hi,
                         "ci_width": hi - lo, "n_bootstrap": N_BOOTSTRAP, "block_len": BLOCK_LEN})
            print(f"{level:7s} {name:5s}: MAE={point_mae:,.0f}  "
                  f"95% CI [{lo:,.0f}, {hi:,.0f}]  width={hi-lo:,.0f}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "90_bootstrap_mae_ci.csv", index=False)
    print(f"\nSaved {RESULTS / '90_bootstrap_mae_ci.csv'}")


if __name__ == "__main__":
    main()
