"""Formal structural-break test on daily forecast loss, replacing the
private research-desk note's informal equal-half MAE comparison.

CORRECTION, 2026-09-16, same day: this test alone found what looked like a
significant break, but does NOT control for calendar seasonality. Run
74_regime_break_deseasonalised.py before citing any result from this
script; it reruns the identical test on a deseasonalised residual and
found the "break" does not survive (p goes from ~0.01 to ~0.2, best-fit
date moves to an implausible March 2026). The true finding is very likely
a recurring annual seasonal cost cycle, not a one-time structural break.
See results/74_regime_break_deseasonalised.csv and the corrected entry in
the vault's Report-Evidence-Map.md.

Why this exists:
  private-projects/in-progress/1-Income-Ventures/05-gb-power-trading-research-desk/
  REGIME_SHIFT_NOTE.md (26 Aug 2026) found MAE rose 17-18% for all three
  models in the second half of the common out-of-sample period, timed
  against an imposed midpoint (2 Jul 2025), not an estimated break date.
  That is a real finding but not a formal test: an equal-half split does
  not ask "is there a break, and where," only "is the second half worse
  given a break assumed at the midpoint."

What this does:
  A Quandt-Andrews-style sup-Welch-t test for an unknown-date mean shift in
  the daily absolute-loss series, per model. For each candidate break date
  in the trimmed interior (15%-85% of the sample, the standard trimming
  used to keep enough observations on both sides for the test to have
  power), compute a two-sample Welch t-statistic for a mean shift in daily
  |actual - forecast|. The test statistic is the maximum |t| over all
  candidates (the date where a break, if present, best explains the data).
  Asymptotic critical values for this sup-statistic require tables
  (Andrews, 1993) that assume regression-residual structure this script
  does not have; instead the p-value is computed by a bootstrap null: the
  daily loss series is block-bootstrapped (blocks preserve short-run
  autocorrelation, unlike an i.i.d. shuffle) with no true break, and the
  same sup-statistic is computed many times to build an empirical null
  distribution.

Inputs:  data/processed/predictions_{lear,xgb,lstm}_h48.parquet (same
         common-sample join as src/08_model_comparison.py)
Outputs: results/71_regime_break_test.csv (per model: best break date,
         sup-t statistic, bootstrap p-value, mean loss before/after)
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

MODELS = mc.MODELS
TRIM = 0.15  # standard Andrews (1993) trimming, keeps >=15% of sample each side
N_BOOTSTRAP = 2000
BLOCK_LEN = 14  # ~2 weeks, preserves short-run daily autocorrelation
RNG_SEED = 20260916


def daily_loss_series(horizon: int = 48) -> tuple[pd.DataFrame, dict[str, str]]:
    df = mc.load_common(horizon)
    agg = {"actual": (mc.TARGET, "sum")}
    agg.update({m: (c, "sum") for m, c in MODELS.items()})
    daily = df.groupby("settlementDate").agg(**agg).sort_index()
    for m in MODELS:
        daily[f"loss_{m}"] = (daily["actual"] - daily[m]).abs()
    return daily, MODELS


def sup_welch_t(loss: np.ndarray, trim: float = TRIM) -> tuple[int, float]:
    """Max |Welch t| over trimmed candidate break indices, vectorised via
    cumulative sums (O(n) total, not O(n) candidates each an O(n) t-test).
    Returns (best_index, sup_t). best_index is the first index of the
    "after" segment."""
    n = len(loss)
    lo = int(np.ceil(n * trim))
    hi = int(np.floor(n * (1 - trim)))
    k = np.arange(lo, hi)  # candidate split points

    cs = np.concatenate(([0.0], np.cumsum(loss)))
    cs2 = np.concatenate(([0.0], np.cumsum(loss.astype(np.float64) ** 2)))
    total, total2 = cs[-1], cs2[-1]

    n_a = k
    n_b = n - k
    sum_a, sum_b = cs[k], total - cs[k]
    sum2_a, sum2_b = cs2[k], total2 - cs2[k]

    mean_a, mean_b = sum_a / n_a, sum_b / n_b
    # sample variance from sum of squares: var = (sum2 - n*mean^2) / (n-1)
    var_a = (sum2_a - n_a * mean_a ** 2) / np.maximum(n_a - 1, 1)
    var_b = (sum2_b - n_b * mean_b ** 2) / np.maximum(n_b - 1, 1)

    se = np.sqrt(var_a / n_a + var_b / n_b)
    t = np.divide(mean_a - mean_b, se, out=np.zeros_like(se), where=se > 0)

    best_pos = np.argmax(np.abs(t))
    return int(k[best_pos]), float(t[best_pos])


def block_bootstrap_null(loss: np.ndarray, n_boot: int, block_len: int,
                          rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap: resample the loss series with no break
    imposed, recompute the sup-t statistic each time. Under this null the
    series has whatever short-run autocorrelation the blocks carry, but no
    genuine mean shift, since blocks are drawn with replacement from the
    same single series."""
    n = len(loss)
    n_blocks = int(np.ceil(n / block_len))
    stats_null = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        resampled = np.concatenate(
            [np.take(loss, np.arange(s, s + block_len) % n) for s in starts]
        )[:n]
        _, t = sup_welch_t(resampled)
        stats_null[i] = abs(t)
    return stats_null


def run(horizon: int = 48):
    daily, models = daily_loss_series(horizon)
    dates = daily.index.to_numpy()
    rng = np.random.default_rng(RNG_SEED)

    rows = []
    for m in models:
        loss = daily[f"loss_{m}"].to_numpy()
        idx, t_obs = sup_welch_t(loss)
        break_date = pd.Timestamp(dates[idx]).date()

        null = block_bootstrap_null(loss, N_BOOTSTRAP, BLOCK_LEN, rng)
        p = (null >= abs(t_obs)).mean()

        before, after = loss[:idx], loss[idx:]
        rows.append({
            "model": m,
            "n_days": len(loss),
            "best_break_date": break_date,
            "days_before": len(before),
            "days_after": len(after),
            "mean_abs_loss_before": before.mean(),
            "mean_abs_loss_after": after.mean(),
            "pct_change": (after.mean() - before.mean()) / before.mean() * 100,
            "sup_welch_t": t_obs,
            "bootstrap_p_value": p,
            "significant_at_0.05": p < 0.05,
        })
        print(f"{m:5s}: best break {break_date}, sup-t={t_obs:6.2f}, "
              f"bootstrap p={p:.4f}, loss {before.mean():,.0f} -> "
              f"{after.mean():,.0f} GBP/day ({rows[-1]['pct_change']:+.1f}%)")

    out = pd.DataFrame(rows)
    out_path = RESULTS / "71_regime_break_test.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")
    print(f"\nMethod: sup-Welch-t over trimmed candidate breaks "
          f"({TRIM:.0%} trim), p-value from a {BLOCK_LEN}-day block "
          f"bootstrap null ({N_BOOTSTRAP} draws).")


if __name__ == "__main__":
    run()
