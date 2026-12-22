"""Render two development figures from tracked saved predictions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reproduced_figures"


def main():
    nested = pd.read_parquet(ROOT / "results/265_nested_predictions.parquet")
    baseline = pd.read_parquet(ROOT / "results/263_dev_baseline_predictions.parquet")
    frame = nested.merge(baseline[["date", "B1", "B6"]], on="date", validate="one_to_one").sort_values("date")
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(frame.date, frame.actual_gbp / 1e6, label="actual", linewidth=1)
    ax.plot(frame.date, frame.nested / 1e6, label="nested", linewidth=1)
    ax.set(xlabel="date", ylabel="GBP millions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "development_predictions.png", dpi=150)
    plt.close(fig)
    errors = [(frame.actual_gbp - frame[name]).abs().mean() / 1e6 for name in ("nested", "B1", "B6")]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["nested", "B1", "B6"], errors)
    ax.set(ylabel="MAE, GBP millions")
    fig.tight_layout()
    fig.savefig(OUT / "development_mae.png", dpi=150)
    plt.close(fig)
    print(OUT / "development_predictions.png")
    print(OUT / "development_mae.png")


if __name__ == "__main__":
    main()
