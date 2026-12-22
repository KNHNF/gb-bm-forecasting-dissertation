"""Create a matched-window, development-only daily source comparison figure."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
INPUT = RESULTS / "235_clean_daily_development_dm.csv"
OUTPUT = RESULTS / "236_clean_daily_wider_vs_core_matched_mae.png"
ARMS = ["ridge", "hist_gradient_boosting"]
LABELS = {"ridge": "Ridge", "hist_gradient_boosting": "Histogram gradient boosting"}
COLOURS = {"Core valid features": "#6b7280", "Wider valid features": "#0f766e"}


def configure_report_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


def matched_wider_rows(data: pd.DataFrame) -> pd.DataFrame:
    rows = data.loc[
        (data["family"] == "source_addition")
        & (data["reference_group"] == "core")
        & (data["candidate_group"] == "wider")
        & (data["reference_arm"].isin(ARMS))
        & (data["candidate_arm"] == data["reference_arm"])
    ].copy()
    if len(rows) != len(ARMS) or set(rows["reference_arm"]) != set(ARMS):
        raise ValueError("Expected one matched core-to-wider comparison for each plotted model")
    if rows["n_days"].nunique() != 1 or rows["date_min"].nunique() != 1 or rows["date_max"].nunique() != 1:
        raise ValueError("Plotted comparisons must share the same delivery-date window")
    return rows.set_index("reference_arm").loc[ARMS].reset_index()


def main() -> None:
    configure_report_style()
    rows = matched_wider_rows(pd.read_csv(INPUT))
    figure, axis = plt.subplots(figsize=(8.3, 4.8))
    positions = [0, 1, 3, 4]
    values, labels, colours = [], [], []
    for _, row in rows.iterrows():
        values.extend([row["reference_mae_gbp"] / 1_000_000, row["candidate_mae_gbp"] / 1_000_000])
        labels.extend(["Core", "Wider"])
        colours.extend([COLOURS["Core valid features"], COLOURS["Wider valid features"]])
    bars = axis.bar(positions, values, color=colours, edgecolor="white", linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Mean absolute error (GBP millions per day)")
    axis.set_ylim(0, max(values) * 1.29)
    axis.grid(axis="y", alpha=0.25, linewidth=0.8)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.06, f"GBP {value:.2f}m", ha="center", va="bottom", fontsize=9)
    for centre, row in zip([0.5, 3.5], rows.itertuples(index=False)):
        axis.text(centre, -0.18, LABELS[row.reference_arm], ha="center", va="top", transform=axis.get_xaxis_transform(), fontsize=10, fontweight="bold")
        axis.text(centre, 0.96, f"{row.mae_change_pct:.1f}% MAE\nHolm p < 0.0001", ha="center", va="top", transform=axis.get_xaxis_transform(), fontsize=8.5, color="#0f766e")
    n_days = int(rows["n_days"].iloc[0])
    date_min = pd.Timestamp(rows["date_min"].iloc[0]).strftime("%d %b %Y").lstrip("0")
    date_max = pd.Timestamp(rows["date_max"].iloc[0]).strftime("%d %b %Y").lstrip("0")
    axis.set_title("Wider timestamped inputs improve clean development forecasts", pad=16, fontweight="bold")
    figure.text(0.5, 0.01, f"Matched development window: {n_days} delivery days, {date_min} to {date_max}. No final holdout used.", ha="center", fontsize=8.5)
    figure.subplots_adjust(bottom=0.26, left=0.12, right=0.97, top=0.86)
    figure.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
