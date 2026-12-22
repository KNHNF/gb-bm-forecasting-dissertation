"""Target-variable distribution figure: linear vs log scale, showing the
heavy right skew already documented in EVALUATION_FIXES.md issue 4
(target max is ~100x the median) but never plotted.

Input:  data/processed/features.parquet (headline table, unchanged)
Output: results/75_target_distribution_figure.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "75_target_distribution_figure.png"

HIST_COLOUR = "#0f766e"
MEDIAN_COLOUR = "#b45309"


def configure_report_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 11,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })


def main() -> None:
    configure_report_style()
    df = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    y = df["approx_cost_gbp"].to_numpy() / 1000  # £ thousands/SP

    median, mean, p99 = np.median(y), np.mean(y), np.percentile(y, 99)
    ymax = y.max()

    figure, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    figure.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.24, wspace=0.28)

    # A full-range linear axis crushes the distribution into a sliver near
    # zero to accommodate the £8m outlier. EPF papers dealing with a
    # heavy-tailed price/cost target (e.g. Deng 2023, Bunn 2021 in this
    # dissertation's own literature) truncate the main-mass view instead
    # of stretching the axis to the extreme; the tail is shown separately
    # in panel (b). p99.5 keeps the view honest about how much mass is
    # being cut, stated in the axis label, rather than hiding it.
    p995 = np.percentile(y, 99.5)
    ax1.hist(y[y <= p995], bins=150, color=HIST_COLOUR, edgecolor="none")
    ax1.axvline(median, color=MEDIAN_COLOUR, linestyle="--", linewidth=1.4,
                label=f"Median £{median:,.0f}k")
    ax1.set_title("(a) Linear scale, truncated at p99.5", pad=10)
    ax1.set_xlabel(f"approx_cost_gbp (GBP thousands/SP, £{p995:,.0f}k cutoff,\n"
                    f"{(y > p995).sum():,} more extreme SPs not shown, see panel b)")
    ax1.set_ylabel("Settlement periods")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper right", frameon=False, fontsize=10)

    # log-scale needs positive values; a small number of SPs have negative
    # or zero approx_cost_gbp (documented: min £-437,011/SP), excluded here
    # only for the log panel's x-axis, not from any modelling step.
    y_pos = y[y > 0]
    ax2.hist(y_pos, bins=np.logspace(np.log10(max(y_pos.min(), 1)), np.log10(ymax), 100),
              color=HIST_COLOUR, edgecolor="none")
    ax2.set_xscale("log")
    ax2.axvline(median, color=MEDIAN_COLOUR, linestyle="--", linewidth=1.4,
                label=f"Median £{median:,.0f}k")
    ax2.axvline(p99, color="#374151", linestyle=":", linewidth=1.4,
                label=f"99th pctile £{p99:,.0f}k")
    ax2.set_title("(b) Log scale (positive SPs only)", pad=10)
    ax2.set_xlabel("approx_cost_gbp (GBP thousands/SP, log axis)")
    ax2.set_ylabel("Settlement periods")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper left", frameon=False, fontsize=10)

    figure.suptitle(
        f"Target is heavily right-skewed: max is {ymax / median:.0f}x the median "
        f"(n={len(y):,} settlement periods)",
        fontsize=12, fontweight="bold", y=0.975,
    )

    figure.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")
    print(f"median=£{median:,.0f}k mean=£{mean:,.0f}k p99=£{p99:,.0f}k max=£{ymax:,.0f}k "
          f"max/median={ymax/median:.1f}x negative_or_zero_SPs={(y <= 0).sum()}")


if __name__ == "__main__":
    main()
