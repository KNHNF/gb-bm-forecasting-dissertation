"""Re-run the structural-break test (71_regime_break_test.py) on
deseasonalised daily loss, to check whether the detected break is a real
one-time shift or an artefact of calendar seasonality.

Why this exists:
  73_plot_regime_break.py's figure showed both the daily loss and the
  thermal constraint cost oscillating up and down roughly once a year
  (high autumn/winter, low spring/summer), not a clean low-then-high step
  at the detected break date. A sup-Welch-t test over unknown break points
  finds the single best two-way split, but cannot distinguish "the market
  changed permanently here" from "this date happened to fall in a
  recurring high-cost season, and a strongly seasonal series will produce
  a significant-looking split somewhere almost by construction." This
  script controls for that by removing a fitted monthly seasonal
  component first, then testing the residual series for a break.

Method:
  Fit month-of-year fixed effects (12 dummies, OLS on the mean) to the
  daily loss series, giving each calendar month its own expected level.
  With only ~2 years of data this is a coarse seasonal estimate (2 cycles
  per month, not enough for a smooth harmonic fit), but it directly tests
  the specific pattern visible in the figure: a recurring annual cycle.
  Subtract the fitted monthly mean, then run the identical sup-Welch-t +
  block-bootstrap test (imported from 71_regime_break_test.py, not
  reimplemented) on the residual series.

Outputs: results/74_regime_break_deseasonalised.csv
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

_spec71 = importlib.util.spec_from_file_location(
    "regime_break", Path(__file__).parent / "71_regime_break_test.py")
rb = importlib.util.module_from_spec(_spec71)
_spec71.loader.exec_module(rb)


def deseasonalise(dates: pd.DatetimeIndex, loss: np.ndarray) -> tuple[np.ndarray, pd.Series]:
    """Subtract each calendar month's mean. Returns (residuals, monthly_means)."""
    s = pd.Series(loss, index=dates)
    monthly_means = s.groupby(s.index.month).transform("mean")
    residual = (s - monthly_means).to_numpy()
    month_summary = s.groupby(s.index.month).mean()
    return residual, month_summary


def run(horizon: int = 48):
    daily, models = rb.daily_loss_series(horizon)
    dates = daily.index
    rng = np.random.default_rng(rb.RNG_SEED)

    rows = []
    for m in models:
        loss = daily[f"loss_{m}"].to_numpy()

        # Raw test (same as 71, recomputed here for a side-by-side row)
        idx_raw, t_raw = rb.sup_welch_t(loss)
        null_raw = rb.block_bootstrap_null(loss, rb.N_BOOTSTRAP, rb.BLOCK_LEN, rng)
        p_raw = (null_raw >= abs(t_raw)).mean()

        # Deseasonalised test
        residual, month_means = deseasonalise(dates, loss)
        idx_ds, t_ds = rb.sup_welch_t(residual)
        null_ds = rb.block_bootstrap_null(residual, rb.N_BOOTSTRAP, rb.BLOCK_LEN, rng)
        p_ds = (null_ds >= abs(t_ds)).mean()

        rows.append({
            "model": m,
            "raw_break_date": pd.Timestamp(dates[idx_raw]).date(),
            "raw_sup_t": t_raw,
            "raw_bootstrap_p": p_raw,
            "raw_significant_0.05": p_raw < 0.05,
            "deseasonalised_break_date": pd.Timestamp(dates[idx_ds]).date(),
            "deseasonalised_sup_t": t_ds,
            "deseasonalised_bootstrap_p": p_ds,
            "deseasonalised_significant_0.05": p_ds < 0.05,
            "seasonal_amplitude_gbp_m": (month_means.max() - month_means.min()) / 1_000_000,
        })
        print(f"{m:5s}: raw break {rows[-1]['raw_break_date']} p={p_raw:.4f} "
              f"({'sig' if p_raw < 0.05 else 'ns'})  |  "
              f"deseasonalised break {rows[-1]['deseasonalised_break_date']} "
              f"p={p_ds:.4f} ({'sig' if p_ds < 0.05 else 'ns'})  |  "
              f"seasonal swing £{rows[-1]['seasonal_amplitude_gbp_m']:.2f}m/day "
              f"(highest month mean minus lowest)")

    out = pd.DataFrame(rows)
    out_path = RESULTS / "74_regime_break_deseasonalised.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    run()
