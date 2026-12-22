"""Tests for src/277 on synthetic outcomes only. No real NESO value is read or needed."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("score277", ROOT / "src" / "277_score_protocol261.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

START, END = "2026-10-21", "2026-11-04"
UNPUBLISHED = {"2026-10-27", "2026-10-28"}
MISSED = {"2026-11-01"}


def london_cutoff(day):
    return S.london_midnight(day)


def write_day(folder, day, ridge, hgb, arms, created_before=True, fallback=()):
    c = london_cutoff(day)
    created = (c - pd.Timedelta(minutes=10)) if created_before else (c + pd.Timedelta(minutes=1))
    (folder / f"244_prospective_clean_forecast_{day}.json").write_text(json.dumps({
        "delivery_date": day, "cutoff_utc": c.isoformat(), "forecast_created_at_utc": created.isoformat(), "snapshot_sha256": "x",
        "models": {"ridge": ridge, "hist_gradient_boosting": hgb}}))
    (folder / f"271_prospective_baselines_{day}.json").write_text(json.dumps({
        "delivery_date": day, "cutoff_utc": c.isoformat(), "created_at_utc": (c - pd.Timedelta(minutes=9)).isoformat(),
        "arms": {k: {"value": v, "fallback": k in fallback} for k, v in arms.items()},
        "b2_dates_used": [str((pd.Timestamp(day) - pd.Timedelta(days=k)).date()) for k in range(6, 13)]}))


def make_world(tmp_path, ridge_noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    fdir = tmp_path / "results"
    fdir.mkdir()
    rows = []
    for day in [str(x.date()) for x in pd.date_range(START, END)]:
        truth = 3e6 + rng.normal(0, 1e6)
        if day not in MISSED:
            arms = {a: truth + rng.normal(0, 1e6) for a in ["B1", "B2", "B3", "B4", "B4c", "B6"]}
            write_day(fdir, day, truth + rng.normal(0, ridge_noise * 1e6), truth + rng.normal(0, 1e6), arms)
        if day not in UNPUBLISHED:
            rows.append({"delivery_date": day, "official_neso_daily_cost_gbp": truth, "n_periods": S.expected_periods(day)})
    out = tmp_path / "outcomes.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return fdir, out


def run(tmp_path, fdir, out, tag="t", **kw):
    od = tmp_path / "out"
    od.mkdir(exist_ok=True)
    return S.main(fdir, out, START, END, od, tag, allow_early=True, **kw), od


def test_expected_periods_clock_change():
    assert S.expected_periods("2026-10-25") == 50
    assert S.expected_periods("2026-03-29") == 46
    assert S.expected_periods("2026-10-24") == 48


def test_flow_counts_unpublished_and_missed_days(tmp_path):
    fdir, out = make_world(tmp_path)
    res, od = run(tmp_path, fdir, out)
    st = {r["delivery_date"]: r["status"] for r in res["flow"]}
    assert st["2026-10-27"].startswith("unpublished") and st["2026-10-28"].startswith("unpublished")
    assert st["2026-11-01"].startswith("missed")
    assert res["flow_counts"]["scored"] == 15 - 3
    daily = pd.read_csv(od / "277_protocol261_daily_t.csv")
    assert not set(daily.delivery_date) & (UNPUBLISHED | MISSED)


def test_fifty_period_day_scored_and_shown_separately(tmp_path):
    fdir, out = make_world(tmp_path)
    res, _ = run(tmp_path, fdir, out)
    cc = res["results"]["secondary"]["clock_change_days"]
    assert cc["dates"] == ["2026-10-25"]
    assert next(r for r in res["flow"] if r["delivery_date"] == "2026-10-25")["periods"] == 50
    assert res["flow_counts"]["scored"] == res["results"]["n"]


def test_50_period_day_with_48_periods_is_incomplete(tmp_path):
    fdir, out = make_world(tmp_path)
    o = pd.read_csv(out)
    o.loc[o.delivery_date == "2026-10-25", "n_periods"] = 48
    o.to_csv(out, index=False)
    res, _ = run(tmp_path, fdir, out)
    assert next(r for r in res["flow"] if r["delivery_date"] == "2026-10-25")["status"].startswith("unpublished")


def test_late_forecast_is_missed_and_not_repaired(tmp_path):
    fdir, out = make_world(tmp_path)
    day = "2026-10-23"
    write_day(fdir, day, 1.0, 1.0, {a: 1.0 for a in ["B1", "B2", "B3", "B4", "B4c", "B6"]}, created_before=False)
    res, _ = run(tmp_path, fdir, out)
    assert next(r for r in res["flow"] if r["delivery_date"] == day)["status"].startswith("missed")


def test_missing_baseline_file_day_excluded(tmp_path):
    fdir, out = make_world(tmp_path)
    (fdir / "271_prospective_baselines_2026-10-22.json").unlink()
    res, _ = run(tmp_path, fdir, out)
    assert next(r for r in res["flow"] if r["delivery_date"] == "2026-10-22")["status"].startswith("incomplete")


def test_errors_and_mae_match_hand_calculation(tmp_path):
    fdir, out = make_world(tmp_path)
    res, od = run(tmp_path, fdir, out)
    daily = pd.read_csv(od / "277_protocol261_daily_t.csv")
    h1 = res["results"]["hypotheses"][0]
    assert h1["ridge_mae"] == pytest.approx((daily.fc_ridge - daily.actual_gbp).abs().mean())
    assert h1["benchmark_mae"] == pytest.approx((daily.fc_B6 - daily.actual_gbp).abs().mean())
    assert h1["mae_ratio"] == pytest.approx(h1["ridge_mae"] / h1["benchmark_mae"])


def test_fixed_b_dm_matches_independent_formula():
    rng = np.random.default_rng(7)
    d = rng.normal(0.4, 1.0, 30)
    n = len(d)
    e = d - d.mean()
    gam = [e[j:] @ e[: n - j] / n for j in range(n)]
    lrv = gam[0] + 2 * sum((1 - j / n) * gam[j] for j in range(1, n))
    assert S.fixed_b_dm(d, 1.0) == pytest.approx(d.mean() / np.sqrt(lrv / n))


def test_good_ridge_rejects_all_three_in_sequence(tmp_path):
    fdir, out = make_world(tmp_path, ridge_noise=0.02)
    res, _ = run(tmp_path, fdir, out)
    hs = res["results"]["hypotheses"]
    assert [h["hypothesis"] for h in hs] == ["H1", "H2", "H3"]
    assert res["results"]["formal"] and all(h["tested"] for h in hs)
    assert hs[0]["rejects"] and hs[0]["t_fixed_b_1.0"] > 3.77


def test_fixed_sequence_stops_after_first_non_rejection(tmp_path):
    fdir, out = make_world(tmp_path, ridge_noise=3.0)
    res, _ = run(tmp_path, fdir, out)
    hs = res["results"]["hypotheses"]
    assert hs[0]["tested"] and not hs[0]["rejects"]
    assert not hs[1]["tested"] and not hs[2]["tested"]


def test_below_ten_days_is_descriptive_only(tmp_path):
    fdir, out = make_world(tmp_path)
    od = tmp_path / "out2"
    od.mkdir()
    res = S.main(fdir, out, "2026-10-21", "2026-10-26", od, "short", allow_early=True)
    assert res["results"]["n"] < 10 and not res["results"]["formal"]
    assert all(h["tested"] is False and h["rejects"] is None for h in res["results"]["hypotheses"])


def test_fallback_days_flagged(tmp_path):
    fdir, out = make_world(tmp_path)
    day = "2026-10-22"
    b = json.loads((fdir / f"271_prospective_baselines_{day}.json").read_text())
    for k in ("B4", "B4c", "B6"):
        b["arms"][k]["fallback"] = True
    (fdir / f"271_prospective_baselines_{day}.json").write_text(json.dumps(b))
    res, _ = run(tmp_path, fdir, out)
    assert res["results"]["secondary"]["fallback_days"]["count"] == 1


def test_refuses_before_window_and_never_overwrites(tmp_path):
    fdir, out = make_world(tmp_path)
    od = tmp_path / "o"
    od.mkdir()
    with pytest.raises(SystemExit):
        S.main(fdir, out, START, END, od, "x", now="2026-11-02T00:00:00Z")
    S.main(fdir, out, START, END, od, "x", now="2026-12-06T00:00:00Z")
    with pytest.raises(FileExistsError):
        S.main(fdir, out, START, END, od, "x", now="2026-12-06T00:00:00Z")


def test_cli_has_no_allow_early_flag_but_has_block():
    src = (ROOT / "src" / "277_score_protocol261.py").read_text(encoding="utf-8")
    assert "--allow-early" not in src and "--block" in src


def test_block_length_recorded_and_default_is_seven(tmp_path):
    fdir, out = make_world(tmp_path)
    res, _ = run(tmp_path, fdir, out)
    assert res["block_length"] == 7 and res["results"]["block_length"] == 7
    res2, _ = run(tmp_path, fdir, out, tag="b3", block=3)
    assert res2["results"]["block_length"] == 3


def test_second_real_run_under_another_tag_refused(tmp_path):
    fdir, out = make_world(tmp_path)
    od = tmp_path / "real"
    od.mkdir()
    S.main(fdir, out, START, END, od, "first", now="2026-12-06T00:00:00Z")
    assert json.loads((od / "277_protocol261_score_first.json").read_text())["allow_early"] is False
    with pytest.raises(FileExistsError, match="second real run"):
        S.main(fdir, out, START, END, od, "second", now="2026-12-06T00:00:00Z")
    S.main(fdir, out, START, END, od, "synthetic", allow_early=True)


def test_synthetic_runs_do_not_block_a_real_run(tmp_path):
    fdir, out = make_world(tmp_path)
    od = tmp_path / "mix"
    od.mkdir()
    S.main(fdir, out, START, END, od, "synth", allow_early=True)
    S.main(fdir, out, START, END, od, "real", now="2026-12-06T00:00:00Z")


def test_duplicate_outcome_rows_use_earliest_published_and_are_counted(tmp_path):
    fdir, out = make_world(tmp_path)
    o = pd.read_csv(out)
    o["outcome_published_at_utc"] = "2026-12-01T00:00:00+00:00"
    good = o[o.delivery_date == "2026-10-22"].iloc[0]
    late = good.copy()
    late["official_neso_daily_cost_gbp"] = 1.0
    late["outcome_published_at_utc"] = "2026-12-02T00:00:00+00:00"
    o = pd.concat([pd.DataFrame([late]), o], ignore_index=True)
    o.to_csv(out, index=False)
    res, od = run(tmp_path, fdir, out)
    assert res["duplicate_outcome_rows_dropped"] == 1
    daily = pd.read_csv(od / "277_protocol261_daily_t.csv")
    assert daily.loc[daily.delivery_date == "2026-10-22", "actual_gbp"].iloc[0] == pytest.approx(good["official_neso_daily_cost_gbp"])


def test_naive_outcome_timestamp_excluded(tmp_path):
    fdir, out = make_world(tmp_path)
    o = pd.read_csv(out)
    o["outcome_published_at_utc"] = "2026-12-01T00:00:00"
    o.to_csv(out, index=False)
    res, _ = run(tmp_path, fdir, out)
    assert res["flow_counts"].get("invalid", 0) > 0 and "scored" not in res["flow_counts"]


def test_outcome_published_before_delivery_day_ended_excluded(tmp_path):
    fdir, out = make_world(tmp_path)
    o = pd.read_csv(out)
    o["outcome_published_at_utc"] = "2026-12-01T00:00:00+00:00"
    o.loc[o.delivery_date == "2026-10-22", "outcome_published_at_utc"] = "2026-10-22T12:00:00+00:00"
    o.to_csv(out, index=False)
    res, _ = run(tmp_path, fdir, out)
    st = next(r for r in res["flow"] if r["delivery_date"] == "2026-10-22")["status"]
    assert st.startswith("invalid") and "before the delivery day ended" in st


def test_identical_errors_give_null_t_with_reason(tmp_path):
    fdir, out = make_world(tmp_path)
    o = pd.read_csv(out).set_index("delivery_date")
    for day in o.index:
        f = fdir / f"244_prospective_clean_forecast_{day}.json"
        if not f.exists():
            continue
        v = o.loc[day, "official_neso_daily_cost_gbp"] + 1000.0
        d = json.loads(f.read_text())
        d["models"]["ridge"] = v
        f.write_text(json.dumps(d))
        b = fdir / f"271_prospective_baselines_{day}.json"
        bj = json.loads(b.read_text())
        for k in bj["arms"]:
            bj["arms"][k]["value"] = v
        b.write_text(json.dumps(bj))
    res, od = run(tmp_path, fdir, out)
    h1 = res["results"]["hypotheses"][0]
    assert h1["t_fixed_b_1.0"] is None and "zero long-run variance" in h1["t_note"] and h1["rejects"] is False
    assert h1["mae_ratio"] == pytest.approx(1.0)
    assert "NaN" not in (od / "277_protocol261_score_t.json").read_text()


def test_zero_benchmark_loss_gives_null_ratio(tmp_path):
    fdir, out = make_world(tmp_path)
    o = pd.read_csv(out).set_index("delivery_date")
    for day in o.index:
        b = fdir / f"271_prospective_baselines_{day}.json"
        if not b.exists():
            continue
        bj = json.loads(b.read_text())
        bj["arms"]["B6"]["value"] = float(o.loc[day, "official_neso_daily_cost_gbp"])
        b.write_text(json.dumps(bj))
    res, _ = run(tmp_path, fdir, out)
    h1 = res["results"]["hypotheses"][0]
    assert h1["mae_ratio"] is None and h1["ratio_ci95_block_bootstrap"] is None


@pytest.mark.parametrize("n", [1, 2])
def test_tiny_n_is_descriptive_and_does_not_crash(n):
    d = np.array([1.0, 2.0][:n])
    t = S.fixed_b_dm(d, 1.0)
    assert (np.isnan(t) if n == 1 else np.isfinite(t) or np.isnan(t))
    assert S.dm_note(d, float("nan")).startswith("undefined")
    assert S.num(float("nan")) is None


def test_bad_ridge_gives_large_negative_t_and_no_rejection(tmp_path):
    fdir, out = make_world(tmp_path, ridge_noise=8.0)
    res, _ = run(tmp_path, fdir, out)
    h1 = res["results"]["hypotheses"][0]
    assert h1["t_fixed_b_1.0"] < -1.0 and h1["rejects"] is False and h1["mae_ratio"] > 1


def test_b025_statistic_matches_independent_formula():
    rng = np.random.default_rng(3)
    d = rng.normal(0.3, 1.0, 40)
    n, m = len(d), 0.25 * len(d)
    e = d - d.mean()
    lrv = e @ e / n + 2 * sum((1 - j / m) * (e[j:] @ e[: n - j] / n) for j in range(1, n) if 1 - j / m > 0)
    assert S.fixed_b_dm(d, 0.25) == pytest.approx(d.mean() / np.sqrt(lrv / n))


def test_bootstrap_interval_shape_and_seed():
    rng = np.random.default_rng(5)
    a, b = np.abs(rng.normal(1, 0.3, 30)), np.abs(rng.normal(1.5, 0.3, 30))
    lo, hi = S.block_bootstrap_ratio(a, b)
    assert lo < a.mean() / b.mean() < hi and hi - lo < 1.0
    assert S.block_bootstrap_ratio(a, b) == [lo, hi]


def test_trimmed_ratio_drops_same_days_from_both_arms():
    df = pd.DataFrame({"err_ridge": [10.0, 9.0, 8.0, 1.0, 1.0], "err_B6": [1.0, 1.0, 1.0, 2.0, 4.0]})
    assert S.trimmed(df, "ridge", "B6") == pytest.approx(1.0 / 3.0)


def test_invalid_cutoff_and_baseline_missing_arm_excluded(tmp_path):
    fdir, out = make_world(tmp_path)
    f = fdir / "244_prospective_clean_forecast_2026-10-22.json"
    d = json.loads(f.read_text())
    d["cutoff_utc"] = "2026-10-22T12:00:00+00:00"
    f.write_text(json.dumps(d))
    b = fdir / "271_prospective_baselines_2026-10-23.json"
    bj = json.loads(b.read_text())
    del bj["arms"]["B4c"]
    b.write_text(json.dumps(bj))
    res, _ = run(tmp_path, fdir, out)
    st = {r["delivery_date"]: r["status"] for r in res["flow"]}
    assert st["2026-10-22"].startswith("invalid") and st["2026-10-23"].startswith("incomplete")
