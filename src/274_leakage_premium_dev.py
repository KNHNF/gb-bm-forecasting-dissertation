"""Leakage premium and perfect-prognosis ceiling for the daily NESO cost Ridge. Development, post-hoc descriptive.

Arm A (clean): the wider Ridge of docs/234 on first-vintage inputs; results/234 is reused after an exact refit check.
Arm B (leaky): same rows, model, 30-day refits and 15-day label embargo, with the latest WINDFOR issue, the latest
stored DGWS row, the latest NDF issue before each settlement period (intraday on D), and Elexon EBOCF and DISBSAD for
D-1 in their current, revised version. B_vintage keeps only the three swaps; B_neso_lag adds the NESO cost for D-1.
Arm C (perfect prognosis): WINDFOR, DGWS and NDF replaced by FUELHH wind, AGWS wind and solar and INDO demand for D,
in training and scoring. C_demand_only swaps NDF alone; C_plus_forecasts keeps the forecasts and adds all outturns.
Reads and scores delivery dates <= 2025-09-27 only. Touches no prospective file and not docs/261. Outputs are write-once.
"""

import argparse
import hashlib
import importlib.util
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
RES = ROOT / "results"
EXT = ROOT / "data" / "external"
PROC = ROOT / "data" / "processed"
NDF_CHUNKS = ROOT / "data" / "raw" / "demand_forecast" / "ndf_publish_chunks"
BMRS = "https://data.elexon.co.uk/bmrs/api/v1"
LABEL = "Development, post-hoc descriptive"
SEED = 20261025
REPS = 10_000
BLOCK = 14
CRIT_B1 = 3.77
FETCH_START = pd.Timestamp("2022-04-01")
LAST_DEV_SP_START = pd.Timestamp("2025-09-27T22:30Z")


def load_module(name: str, file_name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S234 = load_module("s234", "234_clean_daily_development_screen.py")
P264 = load_module("p264", "264_test_size_and_power_v2.py")
DEV_END = S234.DEV_END
TARGET = S234.TARGET
WIDER = list(S234.WIDER)

OUT_NAMES = {
    "predictions": "274_leakage_premium_predictions.parquet",
    "metrics": "274_leakage_premium_metrics.csv",
    "inputs": "274_leakage_premium_input_changes.csv",
    "refits": "274_leakage_premium_refit_log.csv",
    "manifest": "274_leakage_premium_manifest.json",
}
CACHE = RES / "274_leakage_premium_outturn_raw.parquet"

SWAPS = {
    "wind_da_earliest_mw": ("windfor_latest", "fuelhh_wind_mean_mw"),
    "da_solar_mean_mw": ("dgws_latest_solar_mean", "agws_solar_mean_mw"),
    "da_solar_peak_mw": ("dgws_latest_solar_peak", "agws_solar_peak_mw"),
    "da_wind_dgws_mean_mw": ("dgws_latest_wind_mean", "agws_wind_mean_mw"),
    "da_wind_dgws_peak_mw": ("dgws_latest_wind_peak", "agws_wind_peak_mw"),
    "ndf_mean_mw": ("ndf_latest_mean", "indo_mean_mw"),
    "ndf_peak_mw": ("ndf_latest_peak", "indo_peak_mw"),
    "ndf_min_mw": ("ndf_latest_min", "indo_min_mw"),
}
DEMAND = ["ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"]
OUTTURN_EXTRA = [outturn for _, outturn in SWAPS.values()]
B_EXTRA = ["dm1_ebocf_net_gbp", "dm1_disbsad_gbp"]
LAG_EXTRA = ["dm1_neso_cost_gbp"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dev_only(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    frame = frame.copy()
    frame[column] = pd.to_datetime(frame[column]).dt.normalize()
    return frame.loc[frame[column] <= DEV_END]


def http_json(url: str) -> dict:
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "gb-bm-forecasting research"})
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_indo(start: pd.Timestamp) -> pd.DataFrame:
    end = min(start + pd.Timedelta(days=27), DEV_END)
    url = f"{BMRS}/demand/outturn?settlementDateFrom={start:%Y-%m-%d}&settlementDateTo={end:%Y-%m-%d}&format=json"
    return pd.DataFrame(http_json(url)["data"]).assign(source="INDO")


def fetch_agws(start: pd.Timestamp) -> pd.DataFrame:
    end = min(start + pd.Timedelta(days=7), LAST_DEV_SP_START.tz_localize(None))
    url = f"{BMRS}/generation/actual/per-type/wind-and-solar?from={start:%Y-%m-%dT%H:%MZ}&to={end:%Y-%m-%dT%H:%MZ}&format=json"
    return pd.DataFrame(http_json(url)["data"]).assign(source="AGWS")


def outturn_raw() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    indo_starts = pd.date_range(FETCH_START, DEV_END, freq="28D")
    agws_starts = pd.date_range(FETCH_START - pd.Timedelta(days=1), DEV_END, freq="7D")
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(fetch_indo, indo_starts)) + list(pool.map(fetch_agws, agws_starts))
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.loc[pd.to_datetime(raw["settlementDate"]) <= DEV_END].reset_index(drop=True)
    with open(CACHE, "xb") as handle:
        raw.to_parquet(handle, index=False)
    return raw


def outturn_features(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["settlementDate"]).dt.normalize()
    raw["publish_utc"] = pd.to_datetime(raw["publishTime"], utc=True)
    indo = raw.loc[raw["source"] == "INDO"].sort_values("publish_utc").drop_duplicates(["date", "settlementPeriod"], keep="last")
    indo = indo.loc[indo["initialDemandOutturn"] > 0]
    g = indo.groupby("date")["initialDemandOutturn"]
    demand = pd.DataFrame({"indo_mean_mw": g.mean(), "indo_peak_mw": g.max(), "indo_min_mw": g.min(), "indo_n_sp": g.size()})
    demand.loc[demand["indo_n_sp"] < 40, ["indo_mean_mw", "indo_peak_mw", "indo_min_mw"]] = np.nan
    agws = raw.loc[raw["source"] == "AGWS"].sort_values("publish_utc").drop_duplicates(["date", "settlementPeriod", "psrType"], keep="last")
    piv = agws.pivot_table(index=["date", "settlementPeriod"], columns="psrType", values="quantity", aggfunc="first")
    piv["wind"] = piv["Wind Onshore"] + piv["Wind Offshore"]
    g = piv.groupby(level="date")
    gen = pd.DataFrame({"agws_solar_mean_mw": g["Solar"].mean(), "agws_solar_peak_mw": g["Solar"].max(),
                        "agws_wind_mean_mw": g["wind"].mean(), "agws_wind_peak_mw": g["wind"].max(), "agws_n_sp": g.size()})
    gen.loc[gen["agws_n_sp"] < 40, ["agws_solar_mean_mw", "agws_solar_peak_mw", "agws_wind_mean_mw", "agws_wind_peak_mw"]] = np.nan
    return demand.join(gen, how="outer")


def fuelhh_wind() -> pd.DataFrame:
    raw = pd.read_parquet(EXT / "elexon_fuel_and_wind_raw.parquet")
    raw = raw.loc[(raw["_kind"] == "fuel") & (raw["fuelType"] == "WIND")]
    raw = dev_only(raw.assign(date=raw["settlementDate"]), "date")
    raw = raw.drop_duplicates(["date", "settlementPeriod"], keep="last")
    g = raw.groupby("date")["generation"]
    out = pd.DataFrame({"fuelhh_wind_mean_mw": g.mean(), "fuelhh_n_sp": g.size()})
    out.loc[out["fuelhh_n_sp"] < 40, "fuelhh_wind_mean_mw"] = np.nan
    return out


def windfor_latest() -> pd.DataFrame:
    frame = dev_only(pd.read_parquet(EXT / "elexon_fuel_and_wind.parquet"), "delivery_date")
    return frame.set_index("delivery_date")[["audit_wind_latest_mw_NOT_ASOF"]].rename(columns={"audit_wind_latest_mw_NOT_ASOF": "windfor_latest"})


def dgws_latest() -> tuple[pd.DataFrame, float]:
    raw = pd.read_parquet(EXT / "elexon_solar_wind_forecast_raw.parquet")
    raw["date"] = pd.to_datetime(raw["settlementDate"]).dt.normalize()
    raw = raw.loc[(raw["date"] == pd.to_datetime(raw["_fetch_day"])) & (raw["date"] <= DEV_END)].copy()
    raw["publish_utc"] = pd.to_datetime(raw["publishTime"], utc=True)
    cutoff = london_cutoff_utc(raw["date"])
    share_post = float((raw["publish_utc"] >= cutoff).mean())
    raw["quantity"] = pd.to_numeric(raw["quantity"], errors="coerce").where(lambda q: (q >= 0) & (q <= 40_000))
    raw = raw.sort_values("publish_utc").drop_duplicates(["date", "settlementPeriod", "psrType"], keep="last")
    piv = raw.pivot_table(index=["date", "settlementPeriod"], columns="psrType", values="quantity", aggfunc="first")
    piv["wind"] = piv["Wind Onshore"] + piv["Wind Offshore"]
    g = piv.groupby(level="date")
    out = pd.DataFrame({"dgws_latest_solar_mean": g["Solar"].mean(), "dgws_latest_solar_peak": g["Solar"].max(),
                        "dgws_latest_wind_mean": g["wind"].mean(), "dgws_latest_wind_peak": g["wind"].max(), "n": g.size()})
    out.loc[out["n"] < 40] = np.nan
    return out.drop(columns="n"), share_post


def london_cutoff_utc(dates: pd.Series) -> pd.Series:
    return pd.DatetimeIndex(dates).tz_localize("Europe/London").tz_convert("UTC").to_series(index=dates.index)


def ndf_latest() -> tuple[pd.DataFrame, dict]:
    rows, empty = [], []
    for path in sorted(NDF_CHUNKS.glob("publish_*.json")):
        day = pd.Timestamp(path.stem.removeprefix("publish_"))
        if day > DEV_END or day < FETCH_START - pd.Timedelta(days=2):
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            empty.append(path.name)
            continue
        rows.append(pd.DataFrame(json.loads(text)))
    raw = pd.concat(rows, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["settlementDate"]).dt.normalize()
    raw = raw.loc[raw["date"] <= DEV_END].copy()
    raw["publish_utc"] = pd.to_datetime(raw["publishTime"], utc=True)
    raw["start_utc"] = pd.to_datetime(raw["startTime"], utc=True)
    raw = raw.loc[raw["publish_utc"] < raw["start_utc"]]
    raw = raw.sort_values("publish_utc").drop_duplicates(["date", "settlementPeriod"], keep="last")
    raw["demand"] = pd.to_numeric(raw["demand"], errors="coerce").where(lambda d: (d > 0) & (d <= 80_000))
    lead_min = (raw["start_utc"] - raw["publish_utc"]).dt.total_seconds() / 60
    post_cut = raw["publish_utc"] >= london_cutoff_utc(raw["date"])
    g = raw.groupby("date")["demand"]
    out = pd.DataFrame({"ndf_latest_mean": g.mean(), "ndf_latest_peak": g.max(), "ndf_latest_min": g.min(), "n": g.size()})
    out.loc[out["n"] < 40] = np.nan
    stats = {"ndf_latest_median_lead_minutes": float(lead_min.median()), "ndf_latest_share_sp_published_after_cutoff": float(post_cut.mean()), "ndf_empty_chunk_files": empty}
    return out.drop(columns="n"), stats


def elexon_dm1() -> pd.DataFrame:
    raw = dev_only(pd.read_parquet(EXT / "elexon_bm_cost_raw.parquet"), "settlement_date")
    raw["date"] = raw["settlement_date"] + pd.Timedelta(days=1)
    raw["dm1_ebocf_net_gbp"] = raw["ebocf_offer_gbp"] + raw["ebocf_bid_gbp"]
    raw["dm1_disbsad_gbp"] = raw["disbsad_cost_gbp"]
    raw["dm1_created_after_d0_cutoff"] = pd.to_datetime(raw["ebocf_max_created_utc"], utc=True) >= london_cutoff_utc(raw["date"])
    return raw.loc[raw["date"] <= DEV_END].set_index("date")[[*B_EXTRA, "dm1_created_after_d0_cutoff"]]


def neso_dm1() -> pd.DataFrame:
    target = dev_only(pd.read_parquet(PROC / "neso_daily_target.parquet"), "date")
    target = target.loc[target["is_complete_settlement_day"]]
    out = target.assign(date=target["date"] + pd.Timedelta(days=1)).set_index("date")[[TARGET]]
    return out.rename(columns={TARGET: "dm1_neso_cost_gbp"}).loc[lambda f: f.index <= DEV_END]


def build_arms(rows: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    ndf, ndf_stats = ndf_latest()
    dgws, dgws_post = dgws_latest()
    side = rows[["date"]].set_index("date")
    side = side.join(windfor_latest()).join(dgws).join(ndf).join(fuelhh_wind()).join(outturn_features(outturn_raw()))
    side = side.join(elexon_dm1()).join(neso_dm1())
    base = rows.set_index("date")
    leaky_cols, outturn_cols, changes = base[WIDER].copy(), base[WIDER].copy(), []
    for column, (leaky, outturn) in SWAPS.items():
        for name, frame, source in (("B", leaky_cols, leaky), ("C", outturn_cols, outturn)):
            replacement = side[source]
            filled = replacement.isna()
            frame[column] = replacement.fillna(base[column])
            diff = (frame[column] - base[column]).abs()
            changes.append({"arm": name, "column": column, "replacement": source, "rows": len(base),
                            "rows_filled_with_clean_value": int(filled.sum()), "rows_changed": int((diff > 1e-9).sum()),
                            "mean_abs_change": float(diff.mean()), "mean_abs_change_pct_of_clean": float((diff / base[column].abs()).mean() * 100)})
    for column in B_EXTRA + LAG_EXTRA:
        changes.append({"arm": "B" if column in B_EXTRA else "B_neso_lag", "column": column, "replacement": "added feature", "rows": len(base),
                        "rows_filled_with_clean_value": 0, "rows_changed": int(side[column].notna().sum()),
                        "mean_abs_change": float(side[column].abs().mean()), "mean_abs_change_pct_of_clean": np.nan})
    arms = {
        "A_clean": (base[WIDER], WIDER),
        "B_vintage": (leaky_cols, WIDER),
        "B_leaky": (leaky_cols.join(side[B_EXTRA]), WIDER + B_EXTRA),
        "B_neso_lag": (leaky_cols.join(side[B_EXTRA + LAG_EXTRA]), WIDER + B_EXTRA + LAG_EXTRA),
        "C_perfect": (outturn_cols, WIDER),
        "C_demand_only": (base[WIDER].assign(**{c: outturn_cols[c] for c in DEMAND}), WIDER),
        "C_plus_forecasts": (base[WIDER].join(side[OUTTURN_EXTRA]), WIDER + OUTTURN_EXTRA),
    }
    info = {**ndf_stats, "dgws_share_stored_rows_published_after_cutoff": dgws_post,
            "elexon_dm1_rows_created_after_d0_cutoff": int(side["dm1_created_after_d0_cutoff"].fillna(False).sum())}
    return arms, pd.DataFrame(changes), info


def predict(rows: pd.DataFrame, features: pd.DataFrame, columns: list[str], arm: str) -> tuple[pd.DataFrame, list]:
    frame = rows[["date", TARGET]].join(features[columns], on="date")
    first_block = rows.loc[S234.MIN_TRAIN_ROWS, "date"]
    preds, refits = [], []
    for block_start in pd.date_range(first_block, DEV_END, freq=f"{S234.REFIT_DAYS}D"):
        test_end = min(block_start + pd.Timedelta(days=S234.REFIT_DAYS - 1), DEV_END)
        train = S234.training_rows(frame, block_start)
        test = frame.loc[frame["date"].between(block_start, test_end)]
        if len(train) < S234.MIN_TRAIN_ROWS or test.empty:
            continue
        model = S234.make_model("ridge").fit(train[columns], train[TARGET])
        preds.append(pd.DataFrame({"date": test["date"].to_numpy(), arm: model.predict(test[columns])}))
        refits.append({"arm": arm, "block_start": block_start, "test_end": test_end, "train_rows": len(train),
                       "train_label_end": train["date"].max(), "test_rows": len(test), "alpha": float(model[-1].alpha_), "features": ",".join(columns)})
    return pd.concat(preds, ignore_index=True), refits


def season(dates: pd.Series) -> pd.Series:
    return dates.dt.month.map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                               6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})


def block_index(n: int, rng: np.random.Generator) -> np.ndarray:
    per = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, n - BLOCK + 1, (REPS, per))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(REPS, -1)[:, :n]


def metrics(pred: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    idx = block_index(len(pred), rng)
    ae = {arm: (pred["actual_gbp"] - pred[arm]).abs().to_numpy() for arm in arms}
    subsets = {"all": np.ones(len(pred), bool), "top_decile_cost": pred["top_decile"].to_numpy(), "other_90pct": ~pred["top_decile"].to_numpy()}
    subsets.update({f"season_{s}": (pred["season"] == s).to_numpy() for s in ("winter", "spring", "summer", "autumn")})
    rows = []
    for subset, mask in subsets.items():
        mi = mask[idx]
        count = mi.sum(1)
        boot_a = (ae["A_clean"][idx] * mi).sum(1) / count
        for arm in arms:
            mae = ae[arm][mask].mean()
            row = {"label": LABEL, "subset": subset, "arm": arm, "days": int(mask.sum()), "mae_gbp": mae, "mae_a_gbp": ae["A_clean"][mask].mean()}
            if arm != "A_clean":
                boot = ((ae[arm][idx] * mi).sum(1) / count) / boot_a
                d = ae["A_clean"][mask] - ae[arm][mask]
                t = float(P264.tstat(d[None, :], len(d))[0])
                row.update({"mae_ratio_vs_a": mae / row["mae_a_gbp"], "ratio_ci95_lo": float(np.nanquantile(boot, 0.025)),
                            "ratio_ci95_hi": float(np.nanquantile(boot, 0.975)), "mae_change_gbp": mae - row["mae_a_gbp"],
                            "fixed_b1_t_arm_better": t, "fixed_b1_crit_one_sided_5pct": CRIT_B1, "reject_5pct": bool(t > CRIT_B1)})
            rows.append(row)
    return pd.DataFrame(rows)


def run(output_dir: Path) -> dict:
    OUT = {key: output_dir / name for key, name in OUT_NAMES.items()}
    existing = [str(path) for path in OUT.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite write-once outputs: {existing}")
    protocol_hash = S234.verify_protocol()
    clean_path = PROC / "clean_daily_development_features.parquet"
    rows = S234.eligible_rows(S234.validate_frame(pd.read_parquet(clean_path)), "wider")
    arms, changes, info = build_arms(rows)
    pred, refits = rows[["date", TARGET]].rename(columns={TARGET: "actual_gbp"}), []
    for arm, (features, columns) in arms.items():
        out, log = predict(rows, features, columns, arm)
        pred = pred.merge(out, on="date", how="left")
        refits += log
    pred = pred.dropna(subset=list(arms)).reset_index(drop=True)
    ref = pd.read_parquet(RES / "234_clean_daily_development_predictions.parquet")
    ref = ref.loc[(ref["group"] == "wider") & (ref["arm"] == "ridge"), ["date", "prediction_gbp"]]
    check = pred[["date", "A_clean"]].merge(ref, on="date", how="outer", indicator=True)
    same_dates = bool((check["_merge"] == "both").all())
    max_diff = float((check["A_clean"] - check["prediction_gbp"]).abs().max())
    if not same_dates or max_diff > 1e-3:
        raise ValueError(f"Arm A refit does not reproduce results/234 (dates match {same_dates}, max diff {max_diff})")
    pred["A_clean"] = pred[["date"]].merge(ref, on="date")["prediction_gbp"].to_numpy()
    if pred["date"].max() > DEV_END:
        raise AssertionError("A scored date is after the development boundary")
    pred["season"] = season(pred["date"])
    threshold = float(pred["actual_gbp"].quantile(0.9))
    pred["top_decile"] = pred["actual_gbp"] >= threshold
    pred["label"] = LABEL
    table = metrics(pred, list(arms))
    with open(OUT["predictions"], "xb") as handle:
        pred.to_parquet(handle, index=False)
    for key, frame in (("metrics", table), ("inputs", changes), ("refits", pd.DataFrame(refits))):
        with open(OUT[key], "xb") as handle:
            handle.write(frame.to_csv(index=False).encode())
    manifest = {"label": LABEL, "protocol_234_sha256": protocol_hash, "clean_input_sha256": sha256_file(clean_path),
                "outturn_cache_sha256": sha256_file(CACHE), "development_end": str(DEV_END.date()),
                "scored_days": int(len(pred)), "first_scored": str(pred["date"].min().date()), "last_scored": str(pred["date"].max().date()),
                "arm_a_reproduces_234": {"same_dates": same_dates, "max_abs_diff_gbp": max_diff},
                "top_decile_threshold_gbp": threshold, "bootstrap": {"block": BLOCK, "reps": REPS, "seed": SEED},
                "dm": "fixed-b Diebold-Mariano, Bartlett kernel, b = 1.0, one-sided, critical value 3.77, d = |e_A| - |e_arm|",
                **info}
    with open(OUT["manifest"], "xb") as handle:
        handle.write(json.dumps(manifest, indent=2).encode())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-development-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RES)
    args = parser.parse_args()
    if not args.confirm_development_only:
        raise SystemExit("Pass --confirm-development-only to run this development, post-hoc descriptive analysis")
    print(json.dumps(run(args.output_dir), indent=2, default=str))
    table = pd.read_csv(args.output_dir / OUT_NAMES["metrics"])
    print(table.loc[table["arm"] != "A_clean", ["subset", "arm", "days", "mae_gbp", "mae_ratio_vs_a", "ratio_ci95_lo", "ratio_ci95_hi", "fixed_b1_t_arm_better", "reject_5pct"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
