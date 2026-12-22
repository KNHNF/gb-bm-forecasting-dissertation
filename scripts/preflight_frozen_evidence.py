"""Read-only metadata checks for evidence/frozen_score_14dec2026. Complements verify.py and computes no forecast error.

python scripts/preflight_frozen_evidence.py [folder]
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

DEFAULT = Path(__file__).resolve().parents[1] / "evidence" / "frozen_score_14dec2026"
SAMPLE = [str(d.date()) for d in pd.date_range("2026-10-21", "2026-11-27")]
EXCLUDED = {"2026-11-07", "2026-11-08", "2026-11-21"}
SCORED = [d for d in SAMPLE if d not in EXCLUDED]
MODELS = {"ridge", "hist_gradient_boosting"}
BASELINES = {"B1", "B2", "B3", "B4", "B4c", "B6"}
EMBARGO = pd.Timedelta(days=15)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def midnight(day):
    return pd.Timestamp(day).tz_localize("Europe/London").tz_convert("UTC")


def periods(day):
    return int((midnight(pd.Timestamp(day) + pd.Timedelta(days=1)) - midnight(day)) / pd.Timedelta(minutes=30))


def check_pair(folder, day):
    path = folder / f"244_prospective_clean_forecast_{day}.json"
    forecast = json.loads(path.read_text(encoding="utf-8"))
    baseline = json.loads((folder / f"271_prospective_baselines_{day}.json").read_text(encoding="utf-8"))
    made, saved = pd.Timestamp(forecast["forecast_created_at_utc"]), pd.Timestamp(baseline["created_at_utc"])
    values = [*forecast["models"].values(), *(arm["value"] for arm in baseline["arms"].values())]
    rules = {
        "delivery date": forecast["delivery_date"] == baseline["delivery_date"] == day,
        "cut-off is London midnight": pd.Timestamp(forecast["cutoff_utc"]) == pd.Timestamp(baseline["cutoff_utc"]) == midnight(day),
        "created before the cut-off": made <= saved < midnight(day),
        "forecast hash recorded by the baseline file": baseline["provenance"]["candidate_forecast_sha256"] == sha(path),
        "model names": set(forecast["models"]) == MODELS,
        "baseline names": set(baseline["arms"]) == BASELINES,
        "finite values": all(math.isfinite(v) for v in values),
        "no fallback arm": not any(arm["fallback"] for arm in baseline["arms"].values()),
        "fixed 15-day embargo": forecast["label_embargo_days"] == 15 and pd.Timestamp(forecast["training_label_end"]) <= pd.Timestamp(day) - EMBARGO,
    }
    gap = (pd.Timestamp(day) - EMBARGO - pd.Timestamp(forecast["training_label_end"])).days
    return [f"{day}: {name}" for name, ok in rules.items() if not ok], gap, "2026-11-08" in (baseline["b2_dates_used"] or [])


def check(folder):
    problems = []
    score = json.loads((folder / "277_protocol261_score_dissertation_look.json").read_text(encoding="utf-8"))
    outcomes = pd.read_csv(folder / "outcomes_35_14dec2026.csv")
    polls = pd.read_csv(folder / "poll_selection.csv")
    flow = {row["delivery_date"]: row["status"] for row in score["flow"]}
    shared = ["delivery_date", "n_periods", "outcome_published_at_utc", "first_poll_sha256"]
    rules = {
        "outcome file hash": sha(folder / "outcomes_35_14dec2026.csv") == score["outcomes_sha256"],
        "35 unique eligible dates": outcomes["delivery_date"].tolist() == SCORED,
        "London period counts": outcomes["n_periods"].tolist() == [periods(d) for d in outcomes["delivery_date"]],
        "finite outcomes": outcomes["official_neso_daily_cost_gbp"].map(math.isfinite).all(),
        "outcomes match poll_selection.csv": outcomes[shared].equals(polls[shared]),
        "poll started after the cut-off": all(pd.Timestamp(t) > midnight(d) for d, t in zip(outcomes["delivery_date"], outcomes["outcome_published_at_utc"], strict=True)),
        "38 dates in the score flow": len(score["flow"]) == len(SAMPLE) and list(flow) == SAMPLE,
        "score flow marks the same 35 dates": [d for d, s in flow.items() if s == "scored"] == SCORED,
        "eight score arms": set(score["results"]["secondary"]["arms"]) == {"ridge", "hgb"} | BASELINES,
    }
    problems += [name for name, ok in rules.items() if not ok]
    names = {f"{stem}_{d}.json" for d in SAMPLE for stem in ("244_prospective_clean_forecast", "271_prospective_baselines")}
    found = {p.name for p in (folder / "forecasts").iterdir()}
    problems += [f"missing or unexpected file: {name}" for name in sorted(names ^ found)]
    gaps, short = {}, []
    for day in SAMPLE if names <= found else []:
        failed, gaps[day], used = check_pair(folder / "forecasts", day)
        problems += failed
        short += [day] if used else []
    return problems, gaps, short


def main(folder=DEFAULT):
    problems, gaps, short = check(Path(folder))
    for problem in problems:
        print("FAIL", problem)
    if problems:
        return 1
    stale = [d for d, gap in gaps.items() if gap > 0]
    print(f"PASS {len(gaps)} forecast pairs, {len(SCORED)} outcomes, 8 arms, hashes, London cut-offs and poll links")
    print(f"KNOWN training labels ended before the age limit on {len(stale)} dates, by up to {max(gaps.values())} days")
    print(f"KNOWN B2 used the incomplete 8 November total on {len(short)} dates: {short[0]} to {short[-1]}" if short else "KNOWN none")
    print("NOT CHECKED: observed period identities, exact publication time, source completeness, confidence intervals")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
