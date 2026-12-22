"""Export static dashboard JSON from results CSVs (no parquet in browser).

Reads results/08_model_comparison_h48.csv and optional 11 outputs, writes
docs/dashboard/data/metrics.json for the static HTML demo.

Run after 08 (and optionally 11):
  python src/12_export_static_dashboard.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "docs" / "dashboard" / "data"


def main():
    cmp_path = RESULTS / "08_model_comparison_h48.csv"
    if not cmp_path.exists():
        raise FileNotFoundError(f"Run script 08 first: {cmp_path}")

    cmp_df = pd.read_csv(cmp_path)
    payload = {
        "source": "08_model_comparison_h48.csv",
        "horizon": 48,
        "common_sample_note": (
            "Script 08: 32,266 SPs inner-joined across LEAR/XGB/LSTM. "
            "Optional script 11 strata use 32,263 SPs after the covariate join."
        ),
        "metrics": cmp_df.to_dict(orient="records"),
    }

    regime_path = RESULTS / "11_regime_spike_analysis.csv"
    if regime_path.exists():
        reg = pd.read_csv(regime_path)
        spike = reg[(reg["stratum_type"] == "spike_status")
                    & (reg["model"].isin(["lear", "xgb", "lstm"]))]
        payload["spike_strata"] = spike.to_dict(orient="records")

    daily_path = RESULTS / "11_daily_vs_sp_summary.csv"
    if daily_path.exists():
        payload["daily_vs_sp"] = pd.read_csv(daily_path).to_dict(orient="records")

    combo_metrics_path = RESULTS / "86_combination_forecast_metrics.csv"
    combo_dm_path = RESULTS / "86_combination_forecast_dm.csv"
    if combo_metrics_path.exists() and combo_dm_path.exists():
        payload["combination_forecast"] = {
            "note": (
                "Equal-weight average of XGBoost and LSTM predictions "
                "(Bates and Granger 1969), zero marginal training cost. "
                "Beats every individual model at per-SP level, "
                "significantly (see dm below)."
            ),
            "metrics": pd.read_csv(combo_metrics_path).to_dict(orient="records"),
            "dm_tests": pd.read_csv(combo_dm_path).to_dict(orient="records"),
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "metrics.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({len(cmp_df)} metric rows)")


if __name__ == "__main__":
    main()
