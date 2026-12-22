"""Development, post-hoc descriptive: component predictability and big-miss attribution for the 234 wider Ridge.

Not a forecasting arm and not evidence for model choice (script 63 already rejected component forecasting).
Uses the 234 wider group, blocks, refit schedule and 15-day embargo. Dates after 2025-09-27 are never read.
Output is write-once.
"""
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent; PROC = ROOT / "data" / "processed"; RES = ROOT / "results"; DOCS = ROOT / "docs"
DEV_END = pd.Timestamp("2025-09-27"); LABEL = "Development, post-hoc descriptive"
COMPONENTS = {
    "energy_imbalance": "neso_energy_imbalance_gbp", "frequency_control": "neso_frequency_control_gbp",
    "positive_reserve": "neso_positive_reserve_gbp", "negative_reserve": "neso_negative_reserve_gbp",
    "constraints": "neso_constraints_gbp", "other": "neso_other_gbp",
}
BLOCKS = {
    "calendar": ["day_of_week", "dow_sin", "dow_cos", "month_sin", "month_cos"], "school_holiday": ["school_holiday_share"],
    "wind": ["wind_da_earliest_mw", "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw"], "solar": ["da_solar_mean_mw", "da_solar_peak_mw"],
    "demand": ["ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"], "dc_requirement": ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max"],
    "ic_trades": ["ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw"], "gas_sap": ["sap_latest_p_kwh"],
}
NAMES = (
    "component_shares.csv", "component_errors.csv", "component_predictions.parquet", "ridge_contributions.parquet",
    "refit_coefficients.csv", "big_miss_days.csv", "big_miss_driver_summary.csv", "rev_curve.csv", "rev_curve.png", "manifest.json")


def load_234():
    spec = importlib.util.spec_from_file_location("screen234", ROOT / "src" / "234_clean_daily_development_screen.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, body):
    with open(path, "xb") as fh: fh.write(body)


def read_dev(path, columns=None):
    frame = pd.read_parquet(path, columns=columns, filters=[("date", "<=", DEV_END)])
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if frame["date"].max() > DEV_END: raise AssertionError("post-development date read")
    return frame


def weekday_month_mean(train, test, column):
    means = train.groupby(["day_of_week", train["date"].dt.month])[column].mean(); fallback = float(train[column].mean())
    return np.array([means.get((int(r.day_of_week), int(r.date.month)), fallback) for r in test.itertuples()], dtype=float)


def fixed_ridge(alpha):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])


def run_blocks(s, rows):
    cols, target = s.WIDER, s.TARGET
    blocks = pd.date_range(rows.loc[s.MIN_TRAIN_ROWS, "date"], DEV_END, freq=f"{s.REFIT_DAYS}D")
    preds, contribs, coefs = [], [], []
    for block_start in blocks:
        test_end = min(block_start + pd.Timedelta(days=s.REFIT_DAYS - 1), DEV_END)
        train = s.training_rows(rows, block_start); test = rows.loc[rows["date"].between(block_start, test_end)].copy()
        if len(train) < s.MIN_TRAIN_ROWS or test.empty: continue
        total = s.make_model("ridge").fit(train[cols], train[target])
        alpha = float(total.named_steps["model"].alpha_)
        scaler, ridge = total.named_steps["scale"], total.named_steps["model"]
        z = (total.named_steps["impute"].transform(test[cols]) - scaler.mean_) / scaler.scale_
        contrib = z * ridge.coef_
        out = pd.DataFrame({"date": test["date"].to_numpy(), "block_start": block_start, "alpha_total": alpha,
                            "train_mean_total": float(train[target].mean()), "intercept_total": float(ridge.intercept_),
                            "actual_total": test[target].to_numpy(), "ridge_total": total.predict(test[cols]),
                            "calmean_total": weekday_month_mean(train, test, target)})
        for name, column in COMPONENTS.items():
            own = s.make_model("ridge").fit(train[cols], train[column])
            out[f"actual_{name}"] = test[column].to_numpy()
            out[f"ridge_{name}"] = own.predict(test[cols])
            out[f"alpha_{name}"] = float(own.named_steps["model"].alpha_)
            out[f"additive_{name}"] = fixed_ridge(alpha).fit(train[cols], train[column]).predict(test[cols])
            out[f"calmean_{name}"] = weekday_month_mean(train, test, column)
        preds.append(out)
        c = pd.DataFrame(contrib, columns=cols); c.insert(0, "date", test["date"].to_numpy())
        contribs.append(c)
        coefs.append(pd.DataFrame({"block_start": block_start, "feature": cols, "coef_per_sd": ridge.coef_, "train_mean": scaler.mean_,
                                   "train_sd": scaler.scale_, "alpha": alpha, "intercept": float(ridge.intercept_)}))
    return pd.concat(preds, ignore_index=True), pd.concat(contribs, ignore_index=True), pd.concat(coefs, ignore_index=True)


def shares(frame, scope):
    total = frame["total"]; diff = frame.diff().dropna()
    contiguous = frame.index.to_series().diff().dt.days.eq(1).to_numpy()[1:]
    diff = diff.loc[contiguous]
    rows = []
    for name in COMPONENTS:
        c = frame[name]
        rows.append({"scope": scope, "component": name, "days": len(frame), "mean_gbp": c.mean(), "level_share": c.mean() / total.mean(),
                     "abs_level_share": c.abs().mean() / frame[list(COMPONENTS)].abs().sum(axis=1).mean(),
                     "sd_gbp": c.std(), "variance_share": np.cov(c, total)[0, 1] / total.var(),
                     "daily_change_variance_share": np.cov(diff[name], diff["total"])[0, 1] / diff["total"].var(), "change_days": len(diff)})
    return rows


def component_errors(pred):
    err_total = pred["ridge_total"] - pred["actual_total"]; sign = np.sign(err_total)
    sum_mae = sum((pred[f"ridge_{n}"] - pred[f"actual_{n}"]).abs().mean() for n in COMPONENTS)
    rows = []
    for n in COMPONENTS:
        e_own = pred[f"ridge_{n}"] - pred[f"actual_{n}"]; e_add = pred[f"additive_{n}"] - pred[f"actual_{n}"]
        mae_cal = (pred[f"calmean_{n}"] - pred[f"actual_{n}"]).abs().mean()
        rows.append({"component": n, "days": len(pred), "mean_actual_gbp": pred[f"actual_{n}"].mean(), "ridge_mae_gbp": e_own.abs().mean(),
                     "calmean_mae_gbp": mae_cal, "skill_vs_calmean": 1 - e_own.abs().mean() / mae_cal if mae_cal > 0 else np.nan,
                     "share_of_summed_component_mae": e_own.abs().mean() / sum_mae,
                     "additive_mae_gbp": e_add.abs().mean(), "share_of_total_abs_error": (sign * e_add).sum() / err_total.abs().sum(),
                     "share_of_total_error_variance": np.cov(e_add, err_total)[0, 1] / err_total.var(),
                     "median_alpha_own": pred[f"alpha_{n}"].median()})
    mae_cal = (pred["calmean_total"] - pred["actual_total"]).abs().mean()
    rows.append({"component": "total", "days": len(pred), "mean_actual_gbp": pred["actual_total"].mean(), "ridge_mae_gbp": err_total.abs().mean(),
                 "calmean_mae_gbp": mae_cal, "skill_vs_calmean": 1 - err_total.abs().mean() / mae_cal, "share_of_summed_component_mae": np.nan,
                 "additive_mae_gbp": err_total.abs().mean(), "share_of_total_abs_error": 1.0, "share_of_total_error_variance": 1.0,
                 "median_alpha_own": pred["alpha_total"].median()})
    return pd.DataFrame(rows)


def block_sums(contrib):
    return pd.DataFrame({b: contrib[cols].sum(axis=1) for b, cols in BLOCKS.items()}, index=contrib.index)


def big_misses(pred, contrib, threshold):
    p = pred.set_index("date"); c = contrib.set_index("date").loc[p.index]; b = block_sums(c)
    p["error_gbp"] = p["ridge_total"] - p["actual_total"]; p["abs_error_gbp"] = p["error_gbp"].abs()
    p["top_decile_day"] = p["actual_total"] >= threshold
    top20 = p["abs_error_gbp"].nlargest(20).index
    p["top20_abs_error"] = p.index.isin(top20)
    sets = {"all_scored": p.index, "top_decile_cost": p.index[p["top_decile_day"]], "top20_abs_error": top20}
    summary = []
    for label, idx in sets.items():
        row = {"set": label, "days": len(idx), "mean_actual_gbp": p.loc[idx, "actual_total"].mean(), "mean_ridge_gbp": p.loc[idx, "ridge_total"].mean(),
               "mean_train_mean_gbp": p.loc[idx, "train_mean_total"].mean(), "mean_error_gbp": p.loc[idx, "error_gbp"].mean(),
               "mae_gbp": p.loc[idx, "abs_error_gbp"].mean()}
        for block in BLOCKS:
            row[f"mean_contrib_{block}_gbp"] = b.loc[idx, block].mean()
            row[f"mean_abs_contrib_{block}_gbp"] = b.loc[idx, block].abs().mean()
        for n in COMPONENTS:
            row[f"mean_error_{n}_gbp"] = (p.loc[idx, f"additive_{n}"] - p.loc[idx, f"actual_{n}"]).mean()
        summary.append(row)
    days = p.loc[p["top_decile_day"] | p["top20_abs_error"]].copy()
    for block in BLOCKS: days[f"contrib_{block}_gbp"] = b.loc[days.index, block]
    for n in COMPONENTS: days[f"error_{n}_gbp"] = days[f"additive_{n}"] - days[f"actual_{n}"]
    top3 = lambda frame: [", ".join(f"{f} {v / 1e6:+.2f}m" for f, v in row.reindex(row.abs().sort_values(ascending=False).index).head(3).items())
                          for _, row in frame.iterrows()]
    days["top_blocks"] = top3(b.loc[days.index]); days["top_features"] = top3(c.loc[days.index])
    days["largest_error_component"] = days[[f"error_{n}_gbp" for n in COMPONENTS]].abs().idxmax(axis=1).str.replace("error_", "").str.replace("_gbp", "")
    keep = ["block_start", "actual_total", "ridge_total", "calmean_total", "train_mean_total", "error_gbp", "abs_error_gbp", "top_decile_day", "top20_abs_error",
            *[f"contrib_{bl}_gbp" for bl in BLOCKS], *[f"error_{n}_gbp" for n in COMPONENTS], "largest_error_component", "top_blocks", "top_features"]
    return days[keep].reset_index().sort_values("abs_error_gbp", ascending=False), pd.DataFrame(summary)


def rev_curve(event, scores, alphas, event_threshold):
    s = event.mean(); rows = []
    hit_false = lambda warn: ((warn & event).sum() / event.sum(), (warn & ~event).sum() / (~event).sum())
    for a in alphas:
        e_clim, e_perf = min(a, s), s * a; row = {"cost_loss_ratio": a, "base_rate": s}
        value = lambda h, f: (e_clim - (f * a * (1 - s) - h * s * (1 - a) + s)) / (e_clim - e_perf)
        for name, score in scores.items():
            best, best_thr = value(0.0, 0.0), np.inf
            for thr in np.unique(score):
                v = value(*hit_false(score >= thr))
                if v > best: best, best_thr = v, thr
            row[f"value_{name}_fixed_rule"] = value(*hit_false(score >= event_threshold))
            row[f"value_{name}_envelope"] = best; row[f"threshold_{name}_envelope_gbp"] = best_thr
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", type=Path, default=RES)
    OUT = {k: parser.parse_args().output_dir / f"275_{k}" for k in NAMES}
    existing = [p.name for p in OUT.values() if p.exists()]
    if existing: raise FileExistsError(f"Refusing to overwrite 275 outputs: {existing}")
    s = load_234()
    feats_path, target_path = PROC / "clean_daily_development_features.parquet", PROC / "neso_daily_target.parquet"
    feats = s.validate_frame(read_dev(feats_path))
    comps = read_dev(target_path, ["date", *COMPONENTS.values()])
    frame = feats.merge(comps, on="date", how="left", validate="one_to_one")
    rows = s.eligible_rows(frame, "wider")
    recon = (rows[list(COMPONENTS.values())].sum(axis=1) - rows[s.TARGET]).abs()
    if rows[list(COMPONENTS.values())].isna().any().any() or recon.max() > 1.0:
        raise ValueError(f"Components do not reconcile to the 234 target, max gap {recon.max():.2f}")

    pred, contrib, coefs = run_blocks(s, rows)
    saved = pd.read_parquet(RES / "234_clean_daily_development_predictions.parquet")
    saved = saved[(saved.group == "wider") & (saved.date <= DEV_END)].pivot(index="date", columns="arm", values="prediction_gbp")
    check = pred.set_index("date")
    repro_ridge = float((check["ridge_total"] - saved.loc[check.index, "ridge"]).abs().max())
    repro_cal = float((check["calmean_total"] - saved.loc[check.index, "calendar_mean"]).abs().max())
    additive_gap = float((check[[f"additive_{n}" for n in COMPONENTS]].sum(axis=1) - check["ridge_total"]).abs().max())
    contrib_gap = float((contrib.set_index("date").sum(axis=1) + check["intercept_total"] - check["ridge_total"]).abs().max())
    if len(check) != len(saved) or repro_ridge > 1.0 or repro_cal > 1.0 or additive_gap > 1.0 or contrib_gap > 1.0:
        raise AssertionError(f"Reproduction failed: ridge {repro_ridge}, calmean {repro_cal}, additive {additive_gap}, contrib {contrib_gap}")

    level = frame.dropna(subset=list(COMPONENTS.values())).set_index("date")[list(COMPONENTS.values())].rename(columns={v: k for k, v in COMPONENTS.items()})
    level["total"] = level.sum(axis=1)
    share_tab = pd.DataFrame(shares(level, "all_development_days") + shares(level.loc[check.index], "wider_scored_days"))
    err_tab = component_errors(pred)
    threshold = float(pred["actual_total"].quantile(0.9))
    days, summary = big_misses(pred, contrib, threshold)
    event = (pred["actual_total"] >= threshold).to_numpy()
    rev = rev_curve(event, {"ridge": pred["ridge_total"].to_numpy(), "calmean": pred["calmean_total"].to_numpy()}, np.round(np.arange(0.01, 1.0, 0.01), 2), threshold)

    for tab in (share_tab, err_tab, days, summary, rev, coefs): tab.insert(0, "label", LABEL)
    write_new(OUT["component_shares.csv"], share_tab.to_csv(index=False).encode())
    write_new(OUT["component_errors.csv"], err_tab.to_csv(index=False).encode())
    write_new(OUT["component_predictions.parquet"], pred.to_parquet(index=False))
    write_new(OUT["ridge_contributions.parquet"], contrib.to_parquet(index=False))
    write_new(OUT["refit_coefficients.csv"], coefs.to_csv(index=False).encode())
    write_new(OUT["big_miss_days.csv"], days.to_csv(index=False).encode())
    write_new(OUT["big_miss_driver_summary.csv"], summary.to_csv(index=False).encode())
    write_new(OUT["rev_curve.csv"], rev.to_csv(index=False).encode())

    import io
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(rev.cost_loss_ratio, rev.value_ridge_envelope, label="Wider Ridge, best threshold (in-sample)", color="#1f5f8b")
    ax.plot(rev.cost_loss_ratio, rev.value_calmean_envelope, label="Weekday-month mean, best threshold (in-sample)", color="#b07a2a")
    ax.plot(rev.cost_loss_ratio, rev.value_ridge_fixed_rule.clip(lower=-0.2), label="Wider Ridge, act if forecast >= event threshold", color="#1f5f8b", linestyle="--")
    ax.plot(rev.cost_loss_ratio, rev.value_calmean_fixed_rule.clip(lower=-0.2), label="Weekday-month mean, same fixed rule", color="#b07a2a", linestyle="--")
    ax.axhline(0, color="grey", linewidth=0.8); ax.set_ylim(-0.2, 1); ax.set_xlabel("Cost/loss ratio C/L"); ax.set_ylabel("Relative economic value")
    ax.set_title(f"Event: top-decile cost day (>= {threshold / 1e6:.1f}m GBP)\n{LABEL}, {len(pred)} days", fontsize=10); ax.legend(frameon=False)
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png", dpi=150); plt.close(fig)
    write_new(OUT["rev_curve.png"], buf.getvalue())

    manifest = {"label": LABEL, "development_end": str(DEV_END.date()), "scored_days": int(len(pred)), "first_date": str(pred.date.min().date()),
                "last_date": str(pred.date.max().date()), "refits": int(pred.block_start.nunique()), "top_decile_threshold_gbp": threshold,
                "top_decile_share_of_total_abs_error": float((pred["ridge_total"] - pred["actual_total"]).abs()[event].sum() / (pred["ridge_total"] - pred["actual_total"]).abs().sum()),
                "fixed_rule_hit_false_alarm": {n: [float((pred[f"{n}_total"] >= threshold)[event].mean()), float((pred[f"{n}_total"] >= threshold)[~event].mean())] for n in ("ridge", "calmean")},
                "max_abs_gap_ridge_vs_234_gbp": repro_ridge, "max_abs_gap_calmean_vs_234_gbp": repro_cal,
                "max_abs_gap_additive_components_vs_total_gbp": additive_gap, "max_abs_gap_contributions_vs_prediction_gbp": contrib_gap,
                "input_sha256": {"features": sha(feats_path), "target": sha(target_path), "predictions_234": sha(RES / "234_clean_daily_development_predictions.parquet")},
                "script_sha256": sha(Path(__file__))}
    write_new(OUT["manifest.json"], json.dumps(manifest, indent=2).encode())
    print(json.dumps(manifest, indent=2))
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:,.3f}".format):
        print(share_tab.drop(columns="label")); print(err_tab.drop(columns="label")); print(summary.drop(columns="label").T)
        print(days[["date", "actual_total", "ridge_total", "error_gbp", "largest_error_component", "top_blocks", "top_features"]].head(25).to_string())
        print(rev.iloc[::10])


if __name__ == "__main__":
    main()
