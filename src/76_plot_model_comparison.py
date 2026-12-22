"""Report-ready figure for the headline model comparison table
(results/08_model_comparison_h48.csv), which has no figure yet.

Output: results/76_model_comparison_figure.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "76_model_comparison_figure.png"

COLOURS = {"lear": "#6b7280", "xgb": "#0f766e", "lstm": "#b45309", "naive_lag48": "#9ca3af"}
MODEL_ORDER = ["naive_lag48", "lear", "xgb", "lstm"]
MODEL_LABELS = {"naive_lag48": "Naive\n(lag-48)", "lear": "LEAR", "xgb": "XGBoost", "lstm": "LSTM"}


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
    df = pd.read_csv(RESULTS / "08_model_comparison_h48.csv")

    figure, axes = plt.subplots(1, 3, figsize=(10.5, 4.6))
    figure.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.16, wspace=0.42)

    panels = [
        ("per_SP", "(a) Per-settlement-period MAE", "MAE (GBP thousands/SP)", 1_000),
        ("per_day", "(b) Daily-aggregate MAE", "MAE (GBP millions/day)", 1_000_000),
        ("spike_top10pct", "(c) Top-decile spike MAE", "MAE (GBP thousands/SP)", 1_000),
    ]
    for axis, (level, title, ylabel, divisor) in zip(axes, panels):
        sub = df[df["level"] == level].set_index("model").loc[MODEL_ORDER]
        values = sub["MAE"] / divisor
        colours = [COLOURS[m] for m in MODEL_ORDER]
        bars = axis.bar(range(len(MODEL_ORDER)), values, color=colours, edgecolor="white", linewidth=0.8)
        axis.set_xticks(range(len(MODEL_ORDER)))
        axis.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
        axis.set_title(title, pad=10)
        axis.set_ylabel(ylabel, labelpad=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25, linewidth=0.8)
        axis.set_axisbelow(True)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,.1f}",
                       ha="center", va="bottom", fontsize=9.5)

    figure.suptitle(
        "Models are indistinguishable per-SP, XGBoost leads at daily aggregate, "
        "all three lose to naive on spikes",
        fontsize=12, fontweight="bold", y=0.975,
    )
    figure.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
