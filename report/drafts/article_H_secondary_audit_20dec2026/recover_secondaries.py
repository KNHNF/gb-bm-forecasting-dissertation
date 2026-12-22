"""Dated descriptive recovery using issued forecasts, no fitting or scorer invocation."""
import ast
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent
INPUT = ROOT / "report/drafts/scoring_inputs_14dec2026"
RESULTS = ROOT / "results"
ARMS = ["ridge", "hgb", "B1", "B2", "B3", "B4", "B4c", "B6"]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def costs(frame):
    return frame.groupby("SETT_DATE").neso_total.sum()

score_path = RESULTS / "277_protocol261_score_dissertation_look.json"
protocol = ROOT / "docs/261_prospective_evaluation_protocol_v6_DRAFT.md"
assert sha(score_path) == "a2f77b945e0072ec998f5bfe4048d069ab0ece88d1b5da2a535bee6a259a474e"
assert sha(protocol) == "975897438dc7f0aef81a73efb473b6f4852ad013b3a2fd37b5208f3562275202"
actual_path = INPUT / "outcomes_35_14dec2026.csv"
assert sha(actual_path) == load(score_path)["outcomes_sha256"]
daily = pd.read_csv(RESULTS / "277_protocol261_daily_dissertation_look.csv")
actual = pd.read_csv(actual_path).set_index("delivery_date")
assert len(daily) == len(actual) == 35 and daily.delivery_date.is_unique
for row in daily.itertuples():
    day = row.delivery_date
    fp = INPUT / "forecasts" / f"244_prospective_clean_forecast_{day}.json"
    bp = INPUT / "forecasts" / f"271_prospective_baselines_{day}.json"
    assert sha(fp) == row.forecast_sha256 and sha(bp) == row.baseline_sha256
    forecasts = load(fp)["models"]
    values = {"ridge": forecasts["ridge"], "hgb": forecasts["hist_gradient_boosting"]}
    values.update({k: v["value"] for k, v in load(bp)["arms"].items()})
    assert np.isclose(row.actual_gbp, actual.loc[day, "official_neso_daily_cost_gbp"], rtol=0, atol=1e-6)
    for arm in ARMS:
        assert np.isclose(getattr(row, f"fc_{arm}"), values[arm], rtol=0, atol=1e-6)
        assert np.isclose(getattr(row, f"err_{arm}"), values[arm] - row.actual_gbp, rtol=0, atol=1e-6)

saved_arms = load(score_path)["results"]["secondary"]["arms"]
for arm in ARMS:
    assert np.isclose(daily[f"err_{arm}"].abs().mean(), saved_arms[arm]["mae"], rtol=0, atol=1e-6)

feature_source = ROOT / "src/244_write_prospective_clean_forecast.py"
features = next(ast.literal_eval(n.value) for n in ast.parse(feature_source.read_text()).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FEATURES" for t in n.targets))
snapshot_rows = []
for forecast_path in sorted((INPUT / "forecasts").glob("244_prospective_clean_forecast_*.json")):
    forecast = load(forecast_path)
    day = forecast["delivery_date"]
    path = ROOT / "data/raw/prospective_clean_snapshots" / day / "snapshot.json"
    record = {"delivery_date": day, "local_exists": path.exists(), "hash_matches_official": False,
              "nonfinite_or_missing": None, "local_sha256": None,
              "official_sha256": forecast["snapshot_sha256"]}
    if path.exists():
        raw = load(path)
        invalid = [name for name in features if not isinstance(raw.get(name), (int, float))
                   or not np.isfinite(raw[name])]
        record.update({"hash_matches_official": sha(path) == forecast["snapshot_sha256"],
                       "nonfinite_or_missing": "|".join(invalid), "local_sha256": sha(path)})
    snapshot_rows.append(record)
pd.DataFrame(snapshot_rows).to_csv(OUT / "snapshot_feature_validity.csv", index=False)

training_path = ROOT / "data/processed/clean_daily_development_features.parquet"
history = pd.read_parquet(training_path)
history = history[history.date <= pd.Timestamp("2026-10-06")].dropna(subset=["neso_daily_cost_gbp", *features])
assert len(history) == 1510 and str(history.date.max().date()) == "2026-10-06"
threshold = history.neso_daily_cost_gbp.quantile(.9)
top = daily.err_ridge.abs().nlargest(3).index
half_term = daily.delivery_date.between("2026-10-24", "2026-11-01")
groups = {"all": daily, "without_3_largest_ridge_losses": daily.drop(top),
          "training_top_decile": daily[daily.actual_gbp >= threshold],
          "half_term_dates_exploratory": daily[half_term], "other_dates_exploratory": daily[~half_term]}
rows = []
for group, frame in groups.items():
    ridge_mae = frame.err_ridge.abs().mean()
    for arm in ARMS:
        mae = frame[f"err_{arm}"].abs().mean()
        rows.append({"group": group, "n": len(frame), "arm": arm, "mae_gbp": mae,
                     "ridge_over_arm": ridge_mae / mae})
pd.DataFrame(rows).to_csv(OUT / "secondary_mae.csv", index=False)
calibration = []
for arm in ARMS:
    x = daily[f"fc_{arm}"]
    y = daily.actual_gbp
    slope, intercept = np.polyfit(x, y, 1)
    calibration.append({"arm": arm, "pearson": x.corr(y), "spearman": x.corr(y, method="spearman"),
                        "forecast_sd_gbp": x.std(), "outcome_sd_gbp": y.std(),
                        "mz_slope": slope, "mz_intercept_gbp": intercept,
                        "error_outcome_correlation": (x-y).corr(y)})
pd.DataFrame(calibration).to_csv(OUT / "calibration_descriptive.csv", index=False)

# Same finite-sample and Bartlett two-lag definitions as src/264.
dm = []
for arm in ("B6", "B4", "B3"):
    d = (daily[f"err_{arm}"].abs() - daily.err_ridge.abs()).to_numpy()
    n = len(d)
    e = d - d.mean()
    lrv = e @ e / n + sum(2 * (1-j/3) * (e[j:] @ e[:-j]) / n for j in (1, 2))
    dm.append({"benchmark": arm, "dm_hln": d.mean() / np.sqrt(d.var(ddof=1)/n) * np.sqrt((n-1)/n),
               "dm_nw2": d.mean() / np.sqrt(lrv/n)})
pd.DataFrame(dm).to_csv(OUT / "dm_descriptive.csv", index=False)

# Each threshold interval has a constant elementary score; linear in alpha.
selected = ["ridge", "hgb", "B4", "B6"]
y = daily.actual_gbp.to_numpy()
theta = np.unique(np.concatenate([y, *[daily[f"fc_{a}"].to_numpy() for a in selected]]))
elementary = {}
for arm in selected:
    x = daily[f"fc_{arm}"].to_numpy()
    over = ((y[:, None] <= theta) & (theta < x[:, None])).mean(axis=0)
    under = ((x[:, None] <= theta) & (theta < y[:, None])).mean(axis=0)
    elementary[arm] = (over, under)
    assert np.isclose(np.sum((over[:-1] + under[:-1]) * np.diff(theta)), daily[f"err_{arm}"].abs().mean())
pd.DataFrame({"threshold_gbp": theta, **{f"{a}_{k}": v for a, pair in elementary.items()
             for k, v in zip(("over", "under"), pair)}}).to_csv(OUT / "murphy_elementary_components.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, alpha in zip(axes, (.1, .5, .9)):
    for arm, (over, under) in elementary.items():
        ax.step(theta/1e6, (1-alpha)*over + alpha*under, where="post", label=arm)
    ax.set_title(f"Underforecast weight {alpha:.1f}")
    ax.set_xlabel("Cost threshold (GBP million)")
axes[0].set_ylabel("Mean elementary loss")
axes[-1].legend()
fig.suptitle("Issued forecasts: descriptive Murphy diagrams, 35 eligible dates")
fig.tight_layout()
fig.savefig(OUT / "murphy_diagrams.png", dpi=180)
plt.close(fig)

poll_dir = ROOT / "data/raw/neso_daily_balancing_costs/polls"
poll_path = poll_dir / "poll_20261220T120530Z.parquet"
poll = pd.read_parquet(poll_path, columns=["SETT_DATE","SETT_PERIOD","neso_total"])
poll_log = pd.read_csv(poll_dir / "polls_log.csv").set_index("file")
assert sha(poll_path) == poll_log.loc[poll_path.name, "sha256"]
revision = []
for row in daily.itertuples():
    frame = poll[poll.SETT_DATE == pd.Timestamp(row.delivery_date)]
    assert sorted(frame.SETT_PERIOD) == list(range(1, row.periods+1))
    revision.append({"delivery_date": row.delivery_date, "first_complete_gbp": row.actual_gbp,
                     "latest_gbp": frame.neso_total.sum(), "revision_gbp": frame.neso_total.sum()-row.actual_gbp})
rev = pd.DataFrame(revision)
rev.to_csv(OUT / "revision_20dec.csv", index=False)
rev_mae = {a: float((daily[f"fc_{a}"]-rev.latest_gbp).abs().mean()) for a in ARMS}

rehearsal = []
for day in ("2026-10-18", "2026-10-19"):
    fp = RESULTS / f"244_prospective_clean_forecast_{day}.json"
    bp = RESULTS / f"271_prospective_baselines_{day}.json"
    for path in sorted(poll_dir.glob("poll_*.parquet")):
        frame = pd.read_parquet(path, columns=["SETT_DATE","SETT_PERIOD","neso_total"],
                                filters=[("SETT_DATE", "==", pd.Timestamp(day))])
        if sorted(frame.SETT_PERIOD) == list(range(1, 49)):
            break
    else:
        raise ValueError(f"No complete archived rehearsal outcome for {day}")
    assert sha(path) == poll_log.loc[path.name, "sha256"]
    assert np.isfinite(frame.neso_total).all()
    val = frame.neso_total.sum()
    f = load(fp)["models"]
    arms = {"ridge": f["ridge"], "hgb": f["hist_gradient_boosting"]}
    if bp.exists():
        arms.update({k: v["value"] for k,v in load(bp)["arms"].items()})
    for arm, pred in arms.items():
        rehearsal.append({"date": day, "arm": arm, "first_complete_poll": path.name,
                          "poll_sha256": sha(path), "forecast_sha256": sha(fp),
                          "baseline_sha256": sha(bp) if bp.exists() else None,
                          "actual_gbp": val, "forecast_gbp": pred, "absolute_error_gbp": abs(pred-val)})
pd.DataFrame(rehearsal).to_csv(OUT / "rehearsal.csv", index=False)
b5_path = ROOT / "data/external/bsuos_forecast_vintages.parquet"
b5_meta = load(b5_path.with_suffix(".meta.json"))
assert sha(b5_path) == b5_meta["features_sha256"]
b5 = pd.read_parquet(b5_path)
b5.delivery_date = b5.delivery_date.dt.strftime("%Y-%m-%d")
partial = daily.merge(b5, on="delivery_date", validate="one_to_one")
assert len(partial) == 11 and (partial.source_available_at_utc < partial.cutoff_utc).all()
partial["fc_B5"] = partial.bsuos_fc_daily_cost_gbpm * 1e6
partial["err_B5"] = partial.fc_B5 - partial.actual_gbp
partial[["delivery_date", "actual_gbp", "fc_B5", "err_B5", "source_available_at_utc", "vintage_name"]].to_csv(OUT / "b5_october_only.csv", index=False)

intervals = []
for candidate in ("ridge", "hgb", "B2", "B4c"):
    for bench in ("B6", "B4", "B3"):
        a = daily[f"err_{candidate}"].abs().to_numpy()
        b = daily[f"err_{bench}"].abs().to_numpy()
        rng = np.random.default_rng(261)
        starts = rng.integers(0, len(a)-7+1, size=(4000, 5))
        indices = (starts[:, :, None] + np.arange(7)).reshape(4000, 35)
        ratio = a[indices].mean(axis=1) / b[indices].mean(axis=1)
        low, high = np.percentile(ratio, [2.5, 97.5])
        intervals.append({"candidate": candidate, "benchmark": bench,
                          "mae_ratio": a.mean()/b.mean(), "percentile_low": low, "percentile_high": high})
pd.DataFrame(intervals).to_csv(OUT / "secondary_ratio_intervals_descriptive.csv", index=False)
summary = {"scope": "descriptive recovery, frozen primary unchanged", "n": 35,
           "training_rows": len(history), "training_q90_gbp": threshold,
           "top_three_ridge_loss_dates": daily.loc[top, "delivery_date"].tolist(),
           "high_cost_n": len(groups["training_top_decile"]),
           "b5_october_only_n": len(partial), "b5_mae_gbp": partial.err_B5.abs().mean(),
           "same_11_day_ridge_mae_gbp": partial.err_ridge.abs().mean(),
           "latest_poll": poll_path.name, "latest_poll_sha256": sha(poll_path),
           "max_absolute_revision_gbp": rev.revision_gbp.abs().max(),
           "latest_vintage_mae_gbp": rev_mae,
           "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [score_path, protocol, actual_path,
                           RESULTS / "277_protocol261_daily_dissertation_look.csv", training_path, feature_source, b5_path, b5_path.with_suffix(".meta.json")]}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))




