"""Read-only viva demonstrations from the saved evidence. No network, no refit, no file in the repository is changed.

python scripts/viva_demo.py chain | score | tamper | leak | spikes | all
"""
import argparse
import hashlib
import json
import runpy
import shutil
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "frozen_score_14dec2026"


def load(prefix, day):
    return json.loads((EVIDENCE / "forecasts" / f"{prefix}_{day}.json").read_text(encoding="utf-8"))


def chain(day="2026-10-21"):
    forecast, baselines = load("244_prospective_clean_forecast", day), load("271_prospective_baselines", day)
    outcome = pd.read_csv(EVIDENCE / "outcomes_35_14dec2026.csv").set_index("delivery_date").loc[day]
    created, cutoff = pd.Timestamp(forecast["forecast_created_at_utc"]), pd.Timestamp(forecast["cutoff_utc"])
    actual = outcome["official_neso_daily_cost_gbp"]
    assert created < cutoff < pd.Timestamp(outcome["outcome_published_at_utc"])
    print(f"One forecast, delivery {day}")
    print(f"  1 forecast written   {created:%d %b %H:%M:%S} UTC, {(cutoff - created).total_seconds() / 60:.0f} minutes before the cut-off")
    print(f"  2 London midnight    {cutoff:%d %b %H:%M:%S} UTC")
    print(f"  3 cost poll complete {pd.Timestamp(outcome['outcome_published_at_utc']):%d %b %H:%M:%S} UTC, {outcome['n_periods']} periods")
    print(f"  last training label  {forecast['training_label_end']}, rows {forecast['training_rows']}")
    print(f"  input hash           {forecast['snapshot_sha256'][:16]}...")
    values = {"Ridge": forecast["models"]["ridge"], "HGB": forecast["models"]["hist_gradient_boosting"],
              **{name: arm["value"] for name, arm in baselines["arms"].items()}}
    print(f"  actual cost          GBP {actual / 1e6:.2f}m")
    for name, value in values.items():
        print(f"    {name:6s} GBP {value / 1e6:6.2f}m   error {(value - actual) / 1e6:+6.2f}m")


def score():
    print("Recompute the frozen score from the saved files")
    try:
        runpy.run_path(str(EVIDENCE / "verify.py"), run_name="__main__")
    except SystemExit as stop:
        assert not stop.code, "the frozen score did not reproduce"


def tamper():
    print("Change one outcome in a temporary copy, then compare hashes")
    recorded = json.loads((EVIDENCE / "277_protocol261_score_dissertation_look.json").read_text(encoding="utf-8"))["outcomes_sha256"]
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(shutil.copy(EVIDENCE / "outcomes_35_14dec2026.csv", folder))
        before = hashlib.sha256(copy.read_bytes()).hexdigest()
        copy.write_bytes(copy.read_bytes().replace(b"14453480.925", b"14453480.926", 1))
        after = hashlib.sha256(copy.read_bytes()).hexdigest()
    assert before == recorded and after != recorded
    print(f"  recorded  {recorded[:24]}...\n  original  {before[:24]}...  match\n  edited    {after[:24]}...  REJECTED (changed by GBP 0.001)")
    print("  Limit: a hash shows that a file changed. It does not show that the file was complete or that training was fresh.")


def leak():
    metrics = pd.read_csv(ROOT / "results" / "274_leakage_premium_metrics.csv")
    metrics = metrics[metrics["subset"].astype(str).str.lower().str.startswith("all")].set_index("arm")["mae_ratio_vs_a"]
    print("What happens when the model sees information from after midnight (779 historical days, MAE ratio to the honest model)")
    for arm, text in {"B_vintage": "later forecast versions", "B_leaky": "plus yesterday's Elexon costs",
                      "C_perfect": "measured values instead of forecasts"}.items():
        print(f"  {text:38s} {metrics[arm]:.3f}")


def spikes():
    result = json.loads((ROOT / "results" / "292_ridge_hgb_by_cost_level.json").read_text(encoding="utf-8"))
    day = "2026-11-26"
    actual = pd.read_csv(EVIDENCE / "outcomes_35_14dec2026.csv").set_index("delivery_date").loc[day, "official_neso_daily_cost_gbp"]
    ridge = load("244_prospective_clean_forecast", day)["models"]["ridge"]
    print(f"{day}  Ridge GBP {ridge/1e6:.2f}m  actual GBP {actual/1e6:.2f}m  signed error GBP {(ridge-actual)/1e6:+.2f}m")
    print("Forecast error only. No financial loss or savings were measured.")
    print("Expensive days use observed cost after delivery. No advance warning was issued.")
    for period, threshold in result["thresholds_gbp"].items():
        print(f"  {period}: actual cost above GBP {threshold/1e6:.3f}m")
    print("Mean absolute error by cost level, GBP m/day")
    print(f"  {'':28s}{'days':>5s}{'Ridge':>9s}{'HGB':>9s}{'Mean':>9s}")
    for period in ("development", "live"):
        for level in ("all", "expensive", "other"):
            row = result[period][level]
            print(f"  {period + ', ' + level:28s}{row['days']:5d}" + "".join(f"{row[a]['mae_gbp_m']:9.3f}" for a in ("ridge", "hgb", "mean_s1")))


DEMOS = {"chain": chain, "score": score, "tamper": tamper, "leak": leak, "spikes": spikes}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("demo", choices=[*DEMOS, "all"])
    chosen = parser.parse_args().demo
    for name in DEMOS if chosen == "all" else [chosen]:
        DEMOS[name]()
        print()
