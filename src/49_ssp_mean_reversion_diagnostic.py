"""Quantifies System Sell Price (SSP) intraday mean reversion directly.

Motivated by a paper-trading side experiment (paper-trade-dashboard, not
part of this repo): a simple distance-from-rolling-mean rule on raw
settlement-period SSP produced large paper profit with a near-100% win
rate, beating an RSI(14) variant of the same idea. That is not evidence of
a tradeable edge (SSP is a settlement calculation, not a bid/ask quote),
but it is evidence that SSP mean-reverts strongly within a day, which is
directly relevant to a result already in this repo: LEAR's one-step-ahead
forecast loses to naive lag-1 persistence (see 00-Master-Note.md, "day-ahead
horizon is the meaningful task"). This script checks whether that lag-1
strength is explained by measurable mean reversion, using features already
in features.parquet, no new data fetched.

Outputs: results/49_ssp_mean_reversion_summary.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def main():
    df = pd.read_parquet(PROC / "features.parquet")
    price = df["systemSellPrice"].to_numpy()

    # Autocorrelation at settlement-period lags 1, 2, 6, 12, 24, 48 (1 day).
    lags = [1, 2, 6, 12, 24, 48]
    acf_vals = acf(price, nlags=48, fft=True)
    lag_table = {lag: round(float(acf_vals[lag]), 4) for lag in lags}

    # Mean-reversion regression: delta_t = alpha + beta * (price_{t-1} - roll_mean48_{t-1}) + eps.
    # beta < 0 and significant means price pulls back toward its own trailing
    # day average, the same effect the paper-trade experiment found.
    roll_mean = pd.Series(price).rolling(48).mean().shift(1)
    price_lag1 = pd.Series(price).shift(1)
    deviation = (price_lag1 - roll_mean)
    delta = pd.Series(price) - price_lag1

    valid = deviation.notna() & delta.notna()
    x = deviation[valid].to_numpy()
    y = delta[valid].to_numpy()

    beta, alpha = np.polyfit(x, y, 1)
    residuals = y - (alpha + beta * x)
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1 - ss_res / ss_tot

    # Half-life of mean reversion in settlement periods, from beta as an AR(1)
    # coefficient on deviation: deviation_t ~= (1 + beta) * deviation_{t-1}.
    persistence = 1 + beta
    half_life_periods = np.log(0.5) / np.log(abs(persistence)) if 0 < abs(persistence) < 1 else None

    lines = [
        "# SSP mean-reversion diagnostic",
        "",
        "Motivated by a paper-trading side experiment outside this repo that",
        "found strong, near-100%-win-rate paper profit from a simple",
        "distance-from-rolling-mean rule on raw settlement-period System Sell",
        "Price. That is not a tradeable finding (SSP is a settlement",
        "calculation, not a bid/ask quote), but the question of whether the",
        "underlying mean reversion is real and already reflected in this",
        "repo's features is a fair one to answer directly.",
        "",
        "## Autocorrelation of systemSellPrice (settlement-period lags)",
        "",
        "| Lag (settlement periods) | ACF |",
        "|---|---|",
    ]
    for lag, val in lag_table.items():
        lines.append(f"| {lag} | {val} |")

    lines += [
        "",
        "## Mean-reversion regression",
        "",
        "`delta_t = alpha + beta * (price_{t-1} - rolling_mean_48_{t-1})`",
        "",
        f"- beta = {beta:.4f}",
        f"- alpha = {alpha:.4f}",
        f"- R-squared = {r_squared:.4f}",
        f"- n = {len(x):,}",
        f"- implied half-life = "
        + (f"{half_life_periods:.1f} settlement periods "
           f"({half_life_periods / 48:.2f} days)" if half_life_periods else "not defined (non-mean-reverting fit)"),
        "",
        "## Interpretation",
        "",
        "A negative beta means a settlement period priced above its own",
        "trailing day average tends to fall next period, and vice versa,",
        "that is mean reversion, measured directly rather than inferred from",
        "backtest profit. A short half-life relative to 48 settlement",
        "periods (one day) means most of the reversion happens within the",
        "same day, consistent with lag1 autocorrelation already being high",
        "enough that lag-1 persistence is a hard baseline to beat at the",
        "settlement-period horizon: this is the same effect the paper-trade",
        "experiment found, not a separate discovery, and it is already",
        "represented in this repo's `systemSellPrice_lag1`,",
        "`systemSellPrice_lag2` and `systemSellPrice_lag48` features. No new",
        "feature is proposed here, this quantifies an effect the existing",
        "features already capture, and offers a mechanistic explanation for",
        "the lag-1-beats-LEAR result already on record.",
    ]

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "49_ssp_mean_reversion_summary.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Lag-1 ACF: {lag_table[1]}")
    print(f"Mean-reversion beta: {beta:.4f} (R-squared {r_squared:.4f}, n={len(x):,})")
    if half_life_periods:
        print(f"Half-life: {half_life_periods:.1f} settlement periods ({half_life_periods/48:.2f} days)")
    print(f"Written: {out_path}")


if __name__ == "__main__":
    main()
