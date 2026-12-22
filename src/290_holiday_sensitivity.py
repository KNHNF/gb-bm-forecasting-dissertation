"""Exploratory holiday-input sensitivity on the 35 scored days. Never replaces the frozen 14 December score.

Training used national Total + local weights (0 to 2); live captures used a truncated first page (0 to about 0.43).
This refits the issued pipeline on the same 1,510 rows and replaces only the live holiday value with the
training-consistent one, recomputed from the complete cached calendar.
"""
import hashlib, importlib.util, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
EVIDENCE = ROOT / "evidence" / "frozen_score_14dec2026"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "290_holiday_sensitivity"
HOLIDAY = "school_holiday_share"
PAGE_ROWS = 32_000
REL_TOL = 1e-6
# Server copy taken read-only on 21 December 2026; 21 October was issued from the laptop.
SNAPSHOTS = [RAW / "prospective_server_snapshots_21dec2026", RAW / "prospective_clean_snapshots"]

_s = importlib.util.spec_from_file_location("issued", ROOT / "src" / "244_write_prospective_clean_forecast.py")
issued = importlib.util.module_from_spec(_s); _s.loader.exec_module(issued)
FEATURES, TARGET = issued.FEATURES, issued.TARGET


def share(rows):
    rows = rows.drop_duplicates(["Local_Authority", "date"], keep="last")
    return (pd.to_numeric(rows.Multiplier) * pd.to_numeric(rows.School_Holiday)).groupby(rows.date).sum()


def fit(train):
    # Same estimators as 244.forecast, kept fitted; main() asserts they reproduce the issued values.
    ridge = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                      ("model", RidgeCV(alphas=np.logspace(-2, 4, 25)))])
    hgb = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("model", HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                                                            l2_regularization=1., random_state=42))])
    return ridge.fit(train[FEATURES], train[TARGET]), hgb.fit(train[FEATURES], train[TARGET])


def issued_inputs(day, sha256):
    """The input row whose bytes match the hash stored in the issue record."""
    for folder in SNAPSHOTS:
        path = folder / day / "snapshot.json"
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            snapshot = json.loads(path.read_text())
            return pd.DataFrame([{f: snapshot[f] for f in FEATURES}], dtype=float)
    raise FileNotFoundError(f"no snapshot matches the issue record for {day}")


def main():
    outcomes = pd.read_csv(EVIDENCE / "outcomes_35_14dec2026.csv").set_index("delivery_date")["official_neso_daily_cost_gbp"]
    history = pd.read_parquet(ROOT / "data/processed/clean_daily_development_features.parquet")
    history["date"] = pd.to_datetime(history["date"]).dt.normalize()
    train = history[history.date <= "2026-10-06"].dropna(subset=[TARGET, *FEATURES])
    assert len(train) == 1510
    ridge, hgb = fit(train)
    slope = ridge.named_steps["model"].coef_[FEATURES.index(HOLIDAY)] / ridge.named_steps["scale"].scale_[FEATURES.index(HOLIDAY)]

    raw = pd.read_parquet(ROOT / "data/external/school_holidays_raw.parquet")
    raw["date"] = pd.to_datetime(raw["Date"]).dt.normalize()
    check = train.set_index("date")[HOLIDAY]
    assert np.allclose(share(raw).reindex(check.index), check, rtol=0, atol=1e-8), "complete-calendar rule differs from training"
    year = raw[raw.vintage_label.eq("2026/27")]
    complete, first_page = share(year), share(year.iloc[:PAGE_ROWS])

    issue = {p.stem[-10:]: json.loads(p.read_text()) for p in sorted((EVIDENCE / "forecasts").glob("244_*.json"))}
    assert len(issue) == 38
    inputs = {day: issued_inputs(day, saved["snapshot_sha256"]) for day, saved in issue.items()}
    for day, saved in issue.items():
        assert saved["training_rows"] == 1510 and saved["training_label_end"] == "2026-10-06"
        pair = [ridge.predict(inputs[day])[0], hgb.predict(inputs[day])[0]]
        assert np.allclose(pair, [saved["models"]["ridge"], saved["models"]["hist_gradient_boosting"]], rtol=REL_TOL, atol=0), day

    rows = []
    for day, actual in outcomes.items():
        date, saved, row = pd.Timestamp(day), issue[day], inputs[day].copy()
        live, consistent = float(row[HOLIDAY].iloc[0]), float(complete[date])
        assert abs(live - float(first_page[date])) < 1e-9, day
        r = {"delivery_date": day, "actual": actual, "holiday_live": live, "holiday_consistent": consistent,
             "ridge_saved": saved["models"]["ridge"], "hgb_saved": saved["models"]["hist_gradient_boosting"]}
        row[HOLIDAY] = consistent
        r["ridge_consistent"], r["hgb_consistent"] = float(ridge.predict(row)[0]), float(hgb.predict(row)[0])
        assert np.isclose(r["ridge_consistent"], r["ridge_saved"] + slope * (consistent - live), rtol=REL_TOL)
        rows.append(r)

    days = pd.DataFrame(rows).set_index("delivery_date")
    frozen = json.loads((EVIDENCE / "277_protocol261_score_dissertation_look.json").read_text())["results"]["secondary"]["arms"]
    mae = lambda column, mask=slice(None): float((days[column] - days["actual"]).abs()[mask].mean())
    bias = lambda column, mask=slice(None): float((days[column] - days["actual"])[mask].mean())
    assert abs(mae("ridge_saved") - frozen["ridge"]["mae"]) < 1 and abs(mae("hgb_saved") - frozen["hgb"]["mae"]) < 1

    benchmarks = {}
    for arm in ("B6", "B4", "B3"):
        values = pd.Series({d: json.loads((EVIDENCE / f"forecasts/271_prospective_baselines_{d}.json").read_text())["arms"][arm]["value"] for d in days.index})
        base = float((values - days["actual"]).abs().mean())
        benchmarks[arm] = {"ratio_saved": mae("ridge_saved") / base, "ratio_consistent": mae("ridge_consistent") / base}
    half_term = (days.index >= "2026-10-24") & (days.index <= "2026-11-01")
    october = train.date >= "2026-10-01"
    summary = {
        "status": "exploratory, run 21 December 2026 after outcomes; does not replace the frozen score",
        "training_rows": len(train), "days": len(days),
        "training_mean_gbp": float(train[TARGET].mean()),
        "training_october_2026": {"rows": int(october.sum()), "mean_gbp": float(train.loc[october, TARGET].mean())},
        "issue_records_with_hash_matched_inputs": len(inputs),
        "issue_records_reproduced_both_models": len(issue),
        "missing_model_inputs_38_dates": int(sum(row.isna().sum().sum() for row in inputs.values())),
        "model_inputs_per_date": len(FEATURES),
        "ridge_gbp_per_unit_holiday": float(slope),
        "ridge": {"days": len(days), "mae_saved": mae("ridge_saved"), "mae_consistent": mae("ridge_consistent"),
                  "bias_saved": bias("ridge_saved"), "bias_consistent": bias("ridge_consistent"), "ratios": benchmarks,
                  "half_term_days": int(half_term.sum()), "half_term_mae_saved": mae("ridge_saved", half_term),
                  "half_term_mae_consistent": mae("ridge_consistent", half_term),
                  "other_mae_saved": mae("ridge_saved", ~half_term), "other_mae_consistent": mae("ridge_consistent", ~half_term)},
        "hgb": {"days": len(days), "mae_saved": mae("hgb_saved"), "mae_consistent": mae("hgb_consistent"),
                "bias_saved": bias("hgb_saved"), "bias_consistent": bias("hgb_consistent")},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    days.to_csv(OUT / "per_day.csv")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
