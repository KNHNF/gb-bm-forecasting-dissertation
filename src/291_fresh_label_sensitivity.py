"""Exploratory stale-label sensitivity on the 35 scored days. Never replaces the frozen 14 December score.

Protocol 261 meant each refit to use every label at least 15 days old. The issued fits stopped at 6 October.
This applies the registered rule once: same models and issued inputs, plus the scored days that were at least
15 days old and already published when each forecast was made. Benchmarks are not refitted, so no ratios.
"""
import importlib.util, json
from pathlib import Path

import numpy as np
import pandas as pd

_s = importlib.util.spec_from_file_location("holiday", Path(__file__).parent / "290_holiday_sensitivity.py")
base = importlib.util.module_from_spec(_s); _s.loader.exec_module(base)
ROOT, EVIDENCE, FEATURES, TARGET = base.ROOT, base.EVIDENCE, base.FEATURES, base.TARGET
OUT = ROOT / "results" / "291_fresh_label_sensitivity"
EMBARGO = pd.Timedelta(days=15)


def eligible(outcomes, delivery, issued_at):
    old_enough = pd.to_datetime(outcomes.index) <= pd.Timestamp(delivery) - EMBARGO
    return outcomes[old_enough & (pd.to_datetime(outcomes.outcome_published_at_utc) < pd.Timestamp(issued_at))]


def score(days, arm):
    error = days[arm] - days.actual
    return {"mae": float(error.abs().mean()), "bias": float(error.mean()),
            "actual_on_forecast_slope": float(np.polyfit(days[arm], days.actual, 1)[0])}


def main():
    outcomes = pd.read_csv(EVIDENCE / "outcomes_35_14dec2026.csv").set_index("delivery_date")
    history = pd.read_parquet(ROOT / "data/processed/clean_daily_development_features.parquet")
    history["date"] = pd.to_datetime(history["date"]).dt.normalize()
    train = history[history.date <= "2026-10-06"].dropna(subset=[TARGET, *FEATURES])[[*FEATURES, TARGET]]
    assert len(train) == 1510
    issue = {d: json.loads((EVIDENCE / f"forecasts/244_prospective_clean_forecast_{d}.json").read_text()) for d in outcomes.index}
    inputs = {d: base.issued_inputs(d, saved["snapshot_sha256"]) for d, saved in issue.items()}

    rows, fits = [], {}
    for day, saved in issue.items():
        extra = tuple(eligible(outcomes, day, saved["forecast_created_at_utc"]).index)
        if extra not in fits:
            new = [inputs[d].assign(**{TARGET: outcomes.official_neso_daily_cost_gbp[d]}) for d in extra]
            fits[extra] = base.fit(pd.concat([train, *new], ignore_index=True))
        ridge, hgb = (float(m.predict(inputs[day])[0]) for m in fits[extra])
        issued = saved["models"]["ridge"], saved["models"]["hist_gradient_boosting"]
        assert extra or np.allclose([ridge, hgb], issued, rtol=base.REL_TOL), day
        rows.append({"delivery_date": day, "actual": outcomes.official_neso_daily_cost_gbp[day], "added_labels": len(extra),
                     "last_label": extra[-1] if extra else "2026-10-06", "ridge_issued": issued[0], "hgb_issued": issued[1],
                     "ridge_fresh": ridge, "hgb_fresh": hgb})
    days = pd.DataFrame(rows).set_index("delivery_date")
    changed = days[days.added_labels > 0]
    arms = ("ridge_issued", "ridge_fresh", "hgb_issued", "hgb_fresh")
    summary = {
        "status": "exploratory, one specification, run 21 December 2026 after outcomes; does not replace the frozen score",
        "dates_with_added_labels": len(changed), "first_changed_date": changed.index[0],
        "max_added_labels": int(days.added_labels.max()),
        "labels_7_to_20_october": "not added: no issued inputs for these dates in the scored sample",
        "changed_dates": {a: score(changed, a) for a in arms}, "all_35_dates": {a: score(days, a) for a in arms},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    days.to_csv(OUT / "per_day.csv")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
