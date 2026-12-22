"""Describe Ridge, HGB and their mean (protocol 261 shadow arm S1) by cost level, from saved forecasts only.

Exploratory. Cost level is defined by the outcome, so this explains errors and gives no evidence of warning skill.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "292_ridge_hgb_by_cost_level.json"
THRESHOLDS = {"development": 12_910_000, "live": 14_610_000}


def table(d, threshold):
    d = d.assign(mean_s1=(d["ridge"] + d["hgb"]) / 2)
    out = {}
    for name, part in {"all": d, "expensive": d[d["actual"] > threshold], "other": d[d["actual"] <= threshold]}.items():
        out[name] = {"days": len(part)}
        for arm in ("ridge", "hgb", "mean_s1"):
            error = part[arm] - part["actual"]
            out[name][arm] = {"mae_gbp_m": round(error.abs().mean() / 1e6, 3), "signed_error_gbp_m": round(error.mean() / 1e6, 3)}
    return out


def main():
    dev = pd.read_parquet(ROOT / "results" / "234_clean_daily_development_predictions.parquet")
    dev = dev[(dev["group"] == "wider") & dev["arm"].isin(["ridge", "hist_gradient_boosting"])]
    dev = dev.pivot(index="date", columns="arm", values=["actual_gbp", "prediction_gbp"])
    dev = pd.DataFrame({"actual": dev["actual_gbp"]["ridge"], "ridge": dev["prediction_gbp"]["ridge"],
                        "hgb": dev["prediction_gbp"]["hist_gradient_boosting"]})
    ev = ROOT / "evidence" / "frozen_score_14dec2026"
    live = pd.read_csv(ev / "outcomes_35_14dec2026.csv").rename(columns={"official_neso_daily_cost_gbp": "actual"})
    models = [json.loads((ev / f"forecasts/244_prospective_clean_forecast_{d}.json").read_text())["models"] for d in live["delivery_date"]]
    live["ridge"] = [m["ridge"] for m in models]
    live["hgb"] = [m["hist_gradient_boosting"] for m in models]
    result = {"status": "exploratory, 21 December 2026; no refit, no selection; does not replace the frozen score",
              "thresholds_gbp": THRESHOLDS, "development": table(dev, THRESHOLDS["development"]), "live": table(live, THRESHOLDS["live"])}
    assert result["development"]["all"]["days"] == 779 and result["live"]["all"]["ridge"]["mae_gbp_m"] == 10.844
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
