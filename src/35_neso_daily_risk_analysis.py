"""Decision ranking, regime and extreme-day analysis for NESO risk outputs."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def load() -> pd.DataFrame:
    risk = pd.read_parquet(PROC / "neso_daily_risk_holdout.parquet")
    features = pd.read_parquet(PROC / "neso_daily_features.parquet")
    cols = ["date", "neso_daily_cost_gbp", "wind_forecast_mean_mw", "availability_total_mw", "neso_constraints_gbp", "neso_energy_imbalance_gbp", "neso_frequency_control_gbp"]
    return risk.merge(features[cols], on="date", how="left")


def rank_table(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.sort_values("risk_probability_xgb", ascending=False).reset_index(drop=True)
    rows = []
    for share in (0.05, 0.10, 0.20):
        n = max(1, round(len(ranked) * share))
        subset = ranked.head(n)
        rows.append({"review_share": share, "review_days": n, "spikes_captured": int(subset.actual_spike.sum()), "spike_recall": subset.actual_spike.mean() * n / frame.actual_spike.sum(), "alert_precision": subset.actual_spike.mean()})
    return pd.DataFrame(rows)


def regime_table(frame: pd.DataFrame) -> pd.DataFrame:
    start = frame.date.min()
    all_features = pd.read_parquet(PROC / "neso_daily_features.parquet")
    prior = all_features.loc[all_features.date < start]
    wind_cut = prior.wind_forecast_mean_mw.median()
    availability_cut = prior.availability_total_mw.median()
    rows = []
    for name, mask in {"low_wind": frame.wind_forecast_mean_mw < wind_cut, "high_wind": frame.wind_forecast_mean_mw >= wind_cut, "low_availability": frame.availability_total_mw < availability_cut, "high_availability": frame.availability_total_mw >= availability_cut}.items():
        subset = frame.loc[mask]
        rows.append({"regime": name, "n_days": len(subset), "actual_spike_rate": subset.actual_spike.mean(), "mean_risk_probability": subset.risk_probability_xgb.mean(), "mean_absolute_point_error_gbp": (subset.neso_daily_cost_gbp - subset.pred_xgb).abs().mean()})
    return pd.DataFrame(rows)


def event_table(frame: pd.DataFrame) -> pd.DataFrame:
    cols = ["date", "neso_daily_cost_gbp", "pred_xgb", "risk_probability_xgb", "actual_spike", "neso_constraints_gbp", "neso_energy_imbalance_gbp", "neso_frequency_control_gbp", "wind_forecast_mean_mw", "availability_total_mw"]
    return frame.nlargest(20, "neso_daily_cost_gbp")[cols].assign(point_error_gbp=lambda x: x.neso_daily_cost_gbp - x.pred_xgb)


def main() -> None:
    frame = load()
    rank_table(frame).to_csv(RESULTS / "35_neso_daily_risk_ranking.csv", index=False)
    regime_table(frame).to_csv(RESULTS / "35_neso_daily_risk_regimes.csv", index=False)
    event_table(frame).to_csv(RESULTS / "35_neso_daily_extreme_days.csv", index=False)
    print(pd.read_csv(RESULTS / "35_neso_daily_risk_ranking.csv").to_string(index=False))


if __name__ == "__main__":
    main()
