"""Score saved prospective forecasts against an outcome file exactly as protocol 261 v6 (frozen) specifies.

Reads, per delivery date D: results/244_prospective_clean_forecast_D.json (Ridge, HGB) and results/271_prospective_baselines_D.json
(B1, B2, B3, B4, B4c, B6), and one outcomes CSV (delivery_date, official_neso_daily_cost_gbp, n_periods; optional outcome_published_at_utc,
first_poll_sha256). Writes one JSON and one per-day CSV, once.

Rules applied (section numbers refer to docs/261): section 6 completeness (46, 48 or 50 periods by London calendar), no forecast before the
cut-off means a missed day, an incomplete or absent outcome means an unpublished day, both are counted and excluded with no repair or
backfill; section 4 fixed-sequence H1 (B6), H2 (B4), H3 (B3) with one-sided fixed-b Diebold-Mariano, Bartlett kernel, b = 1.0, critical
value 3.77; formal test only at n >= 10; section 5 secondary table. Not computed here: top-decile days (needs the training window), the
Murphy diagram, B5, shadow arms. See docs/277_scoring_script_note.md.
"""
import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
SAMPLE_START = "2026-10-21"
SAMPLE_END = "2026-11-27"
WINDOW_OPENS = pd.Timestamp("2026-12-05", tz="UTC")
MIN_FORMAL_N = 10
DEFAULT_BLOCK = 7
CRIT = {1.0: 3.77, 0.25: 2.18}
HYPOTHESES = [("H1", "B6"), ("H2", "B4"), ("H3", "B3")]
ARMS = ["ridge", "hgb", "B1", "B2", "B3", "B4", "B4c", "B6"]
CLOCK_PERIODS = (46, 50)


def london_midnight(day):
    return pd.Timestamp(day).normalize().tz_localize("Europe/London").tz_convert("UTC")


def expected_periods(day):
    d = pd.Timestamp(day).normalize()
    return int((london_midnight(d + pd.Timedelta(days=1)) - london_midnight(d)) / pd.Timedelta(minutes=30))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed_b_dm(d, b=1.0):
    """Fixed-b DM t statistic on loss differentials d (positive favours the candidate); Bartlett kernel, bandwidth M = b * n."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    dbar = d.mean()
    e = d - dbar
    m = b * n
    lrv = float(e @ e) / n
    for j in range(1, n):
        w = 1 - j / m
        if w <= 0:
            break
        lrv += 2 * w * float(e[j:] @ e[:-j]) / n
    if lrv <= 0:
        return float("nan")
    return float(dbar / np.sqrt(lrv / n))


def safe_ratio(a, b):
    return float(a / b) if b != 0 else None


def num(x):
    """JSON-safe number: nan and inf become null."""
    return float(x) if x is not None and np.isfinite(x) else None


def dm_note(d, t):
    if np.isfinite(t):
        return None
    return "undefined: fewer than 2 days" if len(d) < 2 else "undefined: zero long-run variance (constant loss differential)"


def block_bootstrap_ratio(a, bench, block=DEFAULT_BLOCK, reps=4000, seed=261):
    """Moving-block bootstrap 95% interval for mean(a) / mean(bench) on paired absolute errors; null if the ratio is undefined."""
    a = np.asarray(a, dtype=float)
    bench = np.asarray(bench, dtype=float)
    n = len(a)
    k = min(block, n)
    rng = np.random.default_rng(seed)
    starts = np.arange(n - k + 1)
    nb = int(np.ceil(n / k))
    out = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([np.arange(s, s + k) for s in rng.choice(starts, nb)])[:n]
        out[r] = a[idx].mean() / bench[idx].mean() if bench[idx].mean() != 0 else np.nan
    if not np.isfinite(out).all():
        return None
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def load_day(day, forecast_dir):
    """Return (record, status). record holds forecasts by arm; status is 'ok' or a reason the day cannot be scored."""
    fp = Path(forecast_dir) / f"244_prospective_clean_forecast_{day}.json"
    if not fp.exists():
        return None, "missed: no forecast file"
    f = json.loads(fp.read_text(encoding="utf-8"))
    cutoff = london_midnight(day)
    if f.get("delivery_date") != day or pd.Timestamp(f["cutoff_utc"]) != cutoff:
        return None, "invalid: forecast cut-off is not London D0 of its delivery date"
    if pd.Timestamp(f["forecast_created_at_utc"]) >= cutoff:
        return None, "missed: forecast created at or after the cut-off"
    bp = Path(forecast_dir) / f"271_prospective_baselines_{day}.json"
    if not bp.exists():
        return None, "incomplete: no baseline file"
    b = json.loads(bp.read_text(encoding="utf-8"))
    if b.get("delivery_date") != day or pd.Timestamp(b["created_at_utc"]) >= cutoff:
        return None, "incomplete: baseline file invalid or created at or after the cut-off"
    fc = {"ridge": float(f["models"]["ridge"]), "hgb": float(f["models"]["hist_gradient_boosting"])}
    fallback = []
    for arm, v in b["arms"].items():
        fc[arm] = float(v["value"])
        if v.get("fallback"):
            fallback.append(arm)
    if any(a not in fc for a in ARMS):
        return None, "incomplete: baseline file lacks an arm"
    b2 = b.get("b2_dates_used")
    age = int((pd.Timestamp(day) - pd.Timestamp(max(b2))).days) if b2 else None
    return {"forecasts": fc, "fallback_arms": fallback, "b2_age_days": age, "forecast_sha256": sha(fp), "baseline_sha256": sha(bp)}, "ok"


def load_outcome(day, outcomes):
    """Return (value, meta, status) for a delivery date; absent, incomplete or too-early rows are unpublished days."""
    if day not in outcomes.index:
        return None, {}, "unpublished: no outcome row"
    row = outcomes.loc[day]
    n = int(row["n_periods"]) if pd.notna(row["n_periods"]) else -1
    if n != expected_periods(day):
        return None, {"n_periods": n}, f"unpublished: incomplete ({n} of {expected_periods(day)} periods)"
    if pd.isna(row["official_neso_daily_cost_gbp"]):
        return None, {}, "unpublished: no value"
    meta = {"n_periods": n, "first_poll_sha256": row.get("first_poll_sha256") if "first_poll_sha256" in row else None}
    if "outcome_published_at_utc" in row and pd.notna(row["outcome_published_at_utc"]):
        pub = pd.Timestamp(row["outcome_published_at_utc"])
        if pub.tzinfo is None:
            return None, meta, "invalid: outcome publication time has no timezone"
        if pub < london_midnight(pd.Timestamp(day) + pd.Timedelta(days=1)):
            return None, meta, "invalid: outcome published before the delivery day ended"
    return float(row["official_neso_daily_cost_gbp"]), meta, "ok"


def build_table(days, forecast_dir, outcomes):
    rows, flow = [], []
    for day in days:
        rec, fs = load_day(day, forecast_dir)
        val, meta, os_ = load_outcome(day, outcomes) if rec is not None else (None, {}, "not checked")
        if rec is not None and val is None:
            status = os_
        else:
            status = fs if rec is None else "scored"
        flow.append({"delivery_date": day, "status": status, "periods": expected_periods(day)})
        if status != "scored":
            continue
        r = {"delivery_date": day, "actual_gbp": val, "periods": expected_periods(day), "b2_age_days": rec["b2_age_days"],
             "fallback_arms": ",".join(rec["fallback_arms"]), "forecast_sha256": rec["forecast_sha256"], "baseline_sha256": rec["baseline_sha256"],
             "first_poll_sha256": meta.get("first_poll_sha256")}
        for a in ARMS:
            r[f"fc_{a}"] = rec["forecasts"][a]
            r[f"err_{a}"] = rec["forecasts"][a] - val
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(flow)


def arm_summary(df):
    out = {}
    for a in ARMS:
        e = df[f"err_{a}"].to_numpy()
        out[a] = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())), "bias": float(e.mean()),
                  "over_days": int((e > 0).sum()), "under_days": int((e < 0).sum()),
                  "mean_over": float(e[e > 0].mean()) if (e > 0).any() else None, "mean_under": float(e[e < 0].mean()) if (e < 0).any() else None}
    return out


def trimmed(df, a, bench):
    """Ratio on the days left after dropping the three largest absolute-loss days of arm `a`; the same days are dropped from both arms."""
    top = df.assign(_l=df[f"err_{a}"].abs()).nlargest(3, "_l").index
    k = df.drop(top)
    if len(k) == 0:
        return None
    return safe_ratio(k[f"err_{a}"].abs().mean(), k[f"err_{bench}"].abs().mean())


def run_tests(df, block=DEFAULT_BLOCK):
    n = len(df)
    res = {"block_length": block, "n": n, "formal": n >= MIN_FORMAL_N, "hypotheses": [], "secondary": {}}
    if n == 0:
        return res
    active = res["formal"]
    for name, bench in HYPOTHESES:
        ar, ab = df["err_ridge"].abs().to_numpy(), df[f"err_{bench}"].abs().to_numpy()
        d = ab - ar
        t1, t025 = fixed_b_dm(d, 1.0), fixed_b_dm(d, 0.25)
        h = {"hypothesis": name, "benchmark": bench, "ridge_mae": float(ar.mean()), "benchmark_mae": float(ab.mean()), "mae_ratio": safe_ratio(ar.mean(), ab.mean()),
             "ratio_ci95_block_bootstrap": block_bootstrap_ratio(ar, ab, block), "t_fixed_b_1.0": num(t1), "crit_1.0": CRIT[1.0], "t_fixed_b_0.25": num(t025),
             "crit_0.25": CRIT[0.25], "t_note": dm_note(d, t1), "rejects": None, "tested": False}
        if active:
            h["tested"] = True
            h["rejects"] = bool(np.isfinite(t1) and t1 > CRIT[1.0])
            res["hypotheses"].append(h)
            if not h["rejects"]:
                active = False
        else:
            res["hypotheses"].append(h)
    res["secondary"]["arms"] = arm_summary(df)
    sec = {}
    for a in [x for x in ARMS if x != "ridge"]:
        ar, ab = df["err_ridge"].abs().to_numpy(), df[f"err_{a}"].abs().to_numpy()
        sec[a] = {"mae_ratio_ridge_over_arm": safe_ratio(ar.mean(), ab.mean()), "ratio_without_3_largest_ridge_loss_days": trimmed(df, "ridge", a),
                  "ratio_ci95_block_bootstrap": block_bootstrap_ratio(ar, ab, block)}
    res["secondary"]["ratios_vs_ridge"] = sec
    cc = df[df.periods.isin(CLOCK_PERIODS)]
    res["secondary"]["clock_change_days"] = {"dates": cc.delivery_date.tolist(), "arms": arm_summary(cc) if len(cc) else None}
    ages = df.dropna(subset=["b2_age_days"])
    res["secondary"]["b2_by_age"] = {int(k): float(g["err_B2"].abs().mean()) for k, g in ages.groupby("b2_age_days")}
    res["secondary"]["fallback_days"] = {"count": int((df.fallback_arms != "").sum()),
                                           "mean_actual_fallback": float(df.loc[df.fallback_arms != "", "actual_gbp"].mean()) if (df.fallback_arms != "").any() else None,
                                           "mean_actual_other": float(df.loc[df.fallback_arms == "", "actual_gbp"].mean()) if (df.fallback_arms == "").any() else None}
    return res


def main(forecast_dir, outcomes_path, start, end, out_dir, tag, now=None, allow_early=False, block=DEFAULT_BLOCK):
    now = pd.Timestamp(now).tz_convert("UTC") if now is not None else pd.Timestamp.now(tz="UTC")
    if now < WINDOW_OPENS and not allow_early:
        raise SystemExit("Refusing to score before the analysis window opens (5 Dec 2026)")
    out_dir = Path(out_dir)
    jp, cp = out_dir / f"277_protocol261_score_{tag}.json", out_dir / f"277_protocol261_daily_{tag}.csv"
    if jp.exists() or cp.exists():
        raise FileExistsError("Refusing to overwrite a scoring run")
    if not allow_early:
        for prior in out_dir.glob("277_protocol261_score_*.json"):
            if not json.loads(prior.read_text(encoding="utf-8")).get("allow_early", True):
                raise FileExistsError(f"Refusing a second real run: {prior.name} already exists (protocol 261 section 7: run once per look)")
    raw = pd.read_csv(outcomes_path, dtype={"delivery_date": str})
    if "outcome_published_at_utc" in raw:
        raw = raw.assign(_k=pd.to_datetime(raw["outcome_published_at_utc"], utc=True, errors="coerce")).sort_values("_k", kind="stable", na_position="last").drop(columns="_k")
    outcomes = raw.drop_duplicates("delivery_date", keep="first").set_index("delivery_date")
    dropped = len(raw) - len(outcomes)
    days = [str(x.date()) for x in pd.date_range(start, end, freq="D")]
    df, flow = build_table(days, forecast_dir, outcomes)
    counts = flow.status.str.split(":").str[0].value_counts().to_dict()
    result = {"protocol": "docs/261_prospective_evaluation_protocol_v6_DRAFT.md (tag protocol-261-v6-frozen)", "run_at_utc": datetime.now(UTC).isoformat(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "outcomes_file": str(outcomes_path),
              "outcomes_sha256": sha(outcomes_path), "sample": {"start": start, "end": end}, "flow_counts": counts,
              "allow_early": allow_early, "duplicate_outcome_rows_dropped": dropped, "block_length": block,
              "flow": flow.to_dict("records"), "results": run_tests(df, block)}
    jp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    df.to_csv(cp, index=False)
    print(jp)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--forecast-dir", type=Path, default=RESULTS)
    p.add_argument("--outcomes", type=Path, required=True)
    p.add_argument("--start", default=SAMPLE_START)
    p.add_argument("--end", default=SAMPLE_END)
    p.add_argument("--out-dir", type=Path, default=RESULTS)
    p.add_argument("--tag", required=True)
    p.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    a = p.parse_args()
    try:
        main(a.forecast_dir, a.outcomes, a.start, a.end, a.out_dir, a.tag, block=a.block)
    except FileExistsError as e:
        sys.exit(str(e))
