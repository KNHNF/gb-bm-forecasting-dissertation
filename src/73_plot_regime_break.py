"""Report-ready figure for the regime-break finding: daily forecast loss
(XGBoost, the headline daily-aggregate model) against thermal constraint
cost over the same period, break date marked on both panels.

Inputs: src/08_model_comparison.py (daily loss), src/71_regime_break_test.py
        (break date, results/71_regime_break_test.csv),
        results/71b_constraint_breakdown_oct2024.csv (constraint cost)
Output: results/73_regime_break_figure.png
"""

import importlib.util
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "73_regime_break_figure.png"

LOSS_COLOUR = "#0f766e"
CONSTRAINT_COLOUR = "#b45309"
BREAK_COLOUR = "#6b7280"

_spec8 = importlib.util.spec_from_file_location(
    "model_comparison", Path(__file__).parent / "08_model_comparison.py")
mc = importlib.util.module_from_spec(_spec8)
_spec8.loader.exec_module(mc)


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

    break_row = pd.read_csv(RESULTS / "71_regime_break_test.csv")
    break_row = break_row[break_row["model"] == "xgb"].iloc[0]
    break_date = pd.Timestamp(break_row["best_break_date"])

    df = mc.load_common(48)
    daily = df.groupby("settlementDate").agg(
        actual=("approx_cost_gbp", "sum"), xgb=("pred_xgb", "sum")
    ).sort_index()
    daily["loss"] = (daily["actual"] - daily["xgb"]).abs() / 1_000_000  # £m/day

    # Reindex to a continuous daily calendar so missing-data gaps (real: the
    # LSTM common sample has two gaps, 31 and 26 days) break the line
    # instead of being linearly interpolated across, which would draw a
    # fake trough where no data exists.
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range)
    daily["loss_smooth"] = daily["loss"].rolling(21, min_periods=10, center=True).mean()

    tc = pd.read_csv(ROOT / "data" / "raw" / "constraint_breakdown" / "constraint_breakdown_2017-2027.csv")
    tc["Date"] = pd.to_datetime(tc["Date"], format="mixed")
    tc = tc.set_index("Date")["Thermal constraints cost"] / 1_000_000  # £m/day
    tc = tc.reindex(full_range)
    tc_smooth = tc.rolling(21, min_periods=10, center=True).mean()

    figure, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)
    figure.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.11, hspace=0.18)

    ax1.plot(daily.index, daily["loss"], color=LOSS_COLOUR, linewidth=0.6, alpha=0.35)
    ax1.plot(daily.index, daily["loss_smooth"], color=LOSS_COLOUR, linewidth=1.8,
              label="21-day rolling mean")
    ax1.axvline(break_date, color=BREAK_COLOUR, linestyle="--", linewidth=1.2)
    ax1.set_title("(a) XGBoost daily-aggregate forecast loss, common test sample", pad=10)
    ax1.set_ylabel("Absolute loss\n(GBP millions/day)")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", frameon=False, fontsize=10)

    ax2.plot(tc.index, tc.to_numpy(), color=CONSTRAINT_COLOUR, linewidth=0.6, alpha=0.35)
    ax2.plot(tc.index, tc_smooth.to_numpy(), color=CONSTRAINT_COLOUR, linewidth=1.8,
              label="21-day rolling mean")
    ax2.axvline(break_date, color=BREAK_COLOUR, linestyle="--", linewidth=1.2,
                label=f"Raw test best-fit split: {break_date.date()} (not significant after deseasonalising)")
    ax2.set_title("(b) NESO thermal constraint cost, same period", pad=10)
    ax2.set_ylabel("Thermal constraint cost\n(GBP millions/day)")
    ax2.set_xlabel("Date")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.legend(loc="upper left", frameon=False, fontsize=10)

    figure.suptitle(
        "Forecast loss and thermal constraint cost both show a recurring annual seasonal cycle",
        fontsize=12, fontweight="bold", y=0.975,
    )

    figure.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
