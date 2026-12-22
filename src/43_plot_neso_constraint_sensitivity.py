"""Create a report-ready summary figure for the constraint-flow sensitivity."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "43_neso_constraint_sensitivity_figure.png"

BASELINE_COLOUR = "#6b7280"
CONSTRAINT_COLOUR = "#0f766e"
BAR_POSITIONS = (0.0, 1.25)
BAR_WIDTH = 0.46
X_TICK_LABELS = ("Baseline", "+ constraint\nflows")


def configure_report_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def label_currency_bars(axis: plt.Axes, values: list[float]) -> None:
    for position, value in zip(BAR_POSITIONS, values):
        axis.text(
            position,
            value + 0.07,
            f"£{value:.2f}m",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )


def main() -> None:
    configure_report_style()

    comparison = pd.read_csv(RESULTS / "39_neso_constraint_sensitivity_comparison.csv").iloc[0]
    extremes = pd.read_csv(RESULTS / "40_neso_constraint_extreme_analysis.csv").set_index("model")
    colours = [BASELINE_COLOUR, CONSTRAINT_COLOUR]
    overall = [comparison.baseline_mae_gbp / 1_000_000, comparison.constraint_mae_gbp / 1_000_000]
    spike = [extremes.loc["baseline", "spike_mae_gbp"] / 1_000_000, extremes.loc["constraint", "spike_mae_gbp"] / 1_000_000]
    recall = [extremes.loc["baseline", "top_10pct_spike_recall"] * 100, extremes.loc["constraint", "top_10pct_spike_recall"] * 100]

    figure, axes = plt.subplots(1, 3, figsize=(10.2, 5.0))
    figure.subplots_adjust(left=0.07, right=0.99, top=0.74, bottom=0.20, wspace=0.58)

    panels = [
        (axes[0], overall, "(a) Mean daily MAE", "MAE (GBP/day, £ millions)", "-27.3%"),
        (axes[1], spike, "(b) Spike-day MAE", "MAE on spike days (GBP/day, £ millions)", "-19.0%"),
        (axes[2], recall, "(c) Spike-day recall", "Spike-day recall (top 10% by predicted cost)", "+12.96 pp"),
    ]
    for axis, values, title, ylabel, change in panels:
        axis.bar(BAR_POSITIONS, values, color=colours, width=BAR_WIDTH, edgecolor="white", linewidth=0.8)
        axis.set_xticks(BAR_POSITIONS)
        axis.set_xticklabels(X_TICK_LABELS)
        axis.set_xlim(-0.55, 1.8)
        axis.set_title(title, pad=14)
        axis.set_ylabel(ylabel, labelpad=12)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", rotation=0, pad=6)
        if axis is axes[2]:
            for position, value in zip(BAR_POSITIONS, values):
                axis.text(
                    position,
                    value + 2.0,
                    f"{value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                )
            axis.set_ylim(0, 78)
            axis.text(
                sum(BAR_POSITIONS) / 2,
                71.5,
                change,
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
                color=CONSTRAINT_COLOUR,
            )
        else:
            label_currency_bars(axis, values)
            axis.set_ylim(0, max(values) * 1.28)
            axis.text(
                0.5,
                0.94,
                change,
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=12,
                fontweight="bold",
                color=CONSTRAINT_COLOUR,
            )

    figure.suptitle(
        "NESO day-ahead constraint-flow features reduce daily XGBoost error\n"
        "on a matched 363-day holdout (2025-26)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    figure.savefig(OUTPUT, dpi=300)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
