"""Construct rolling ex-ante daily cost-risk labels for the NESO extension."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = PROC / "neso_daily_features.parquet"
OUT = PROC / "neso_daily_risk_labels.parquet"
AUDIT = RESULTS / "30_neso_daily_risk_label_audit.csv"
CALIBRATION_ROWS = 730


def add_risk_labels(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values("date").copy()
    history = out["neso_daily_cost_gbp"].shift(1).rolling(CALIBRATION_ROWS, min_periods=CALIBRATION_ROWS)
    out["risk_threshold_p80_gbp"] = history.quantile(0.80)
    out["risk_threshold_p90_gbp"] = history.quantile(0.90)
    out["risk_threshold_p95_gbp"] = history.quantile(0.95)
    out["spike_top10pct"] = (
        out["neso_daily_cost_gbp"] > out["risk_threshold_p90_gbp"]
    ).astype("boolean")
    out.loc[out["risk_threshold_p90_gbp"].isna(), "spike_top10pct"] = pd.NA
    cost = out["neso_daily_cost_gbp"]
    out["risk_severity"] = np.select(
        [
            cost <= out["risk_threshold_p80_gbp"],
            cost <= out["risk_threshold_p90_gbp"],
            cost <= out["risk_threshold_p95_gbp"],
        ],
        ["normal", "elevated", "stressed"],
        default="extreme",
    )
    out.loc[out["risk_threshold_p90_gbp"].isna(), "risk_severity"] = pd.NA
    return out


def main() -> None:
    features = pd.read_parquet(FEATURES)
    usable = features.loc[features["is_feature_complete"]].copy()
    labels = add_risk_labels(usable)
    labels.to_parquet(OUT, index=False)
    labelled = labels.loc[labels["spike_top10pct"].notna()]
    audit = pd.DataFrame([{
        "n_feature_complete_days": len(labels),
        "n_labelled_days": len(labelled),
        "label_date_min": labelled["date"].min().date().isoformat(),
        "label_date_max": labelled["date"].max().date().isoformat(),
        "spike_rate": labelled["spike_top10pct"].mean(),
    }])
    audit.to_csv(AUDIT, index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
