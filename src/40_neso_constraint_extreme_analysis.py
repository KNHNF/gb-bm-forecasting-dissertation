"""Matched-sample extreme-day and point-ranking comparison for constraint features."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def main() -> None:
    frame = pd.read_parquet(PROC / "neso_constraint_sensitivity_predictions.parquet")
    wide = frame.pivot(index=["date", "actual"], columns="model", values="prediction").reset_index()
    thresholds = pd.read_parquet(PROC / "neso_daily_risk_holdout.parquet")[["date", "spike_threshold_gbp"]]
    wide = wide.merge(thresholds, on="date", how="inner")
    wide["actual_spike"] = wide.actual > wide.spike_threshold_gbp
    rows = []
    for model in ("baseline", "constraint"):
        error = (wide.actual - wide[model]).abs()
        rows.append({"model": model, "n_days": len(wide), "spike_days": int(wide.actual_spike.sum()), "spike_mae_gbp": error[wide.actual_spike].mean(), "overall_mae_gbp": error.mean()})
        ranked = wide.sort_values(model, ascending=False)
        for share in (.05, .10, .20):
            subset = ranked.head(round(len(ranked) * share))
            rows[-1][f"top_{int(share*100)}pct_spikes_captured"] = int(subset.actual_spike.sum())
            rows[-1][f"top_{int(share*100)}pct_spike_recall"] = subset.actual_spike.mean() * len(subset) / wide.actual_spike.sum()
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "40_neso_constraint_extreme_analysis.csv", index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    main()
