"""SCREENING ONLY (not headline): development-only ablation of the new fast-cost sources 207-210.

Target: NESO daily balancing cost (`neso_daily_cost_gbp`). cutoff_rule = headline_london_D0.
Split convention (as src/141 and src/134): rows with `is_feature_complete` in
data/processed/neso_daily_features.parquet; the final holdout is the last HOLDOUT_DAYS (365) of
those rows and is NEVER read for fitting or scoring. An assertion enforces this.
Rolling origin: the last EVAL_DAYS development days are forecast in blocks of REFIT_DAYS; each
block uses a model fitted only on rows strictly before the block start (expanding window).

Feature sets (all lags respect the publication rules):
- F1_lag14 (baseline): F1 with the lag-1/lag-7 NESO cost oracle replaced by NESO cost lag 14/21
  plus the lag-14..20 7-day mean; wind forecast, wind capacity, availability, calendar from F1.
- +207: Elexon EBOCF+DISBSAD daily cost at D-3 and its 7-day sum (replaces the proxy role).
- +208: NESO constraint breakdown at lag 14 (total, thermal, 7-day total).
- +209: Elexon SSP/SBP/NIV daily summaries at D-3.
- +210: day-ahead wind forecast (earliest WINDFOR issue), D-1 wind forecast error, D-1 fuel mix.
Model: HistGradientBoostingRegressor with fixed hyperparameters (NaN-tolerant), seed 42.
DM test: squared-error loss differential vs the previous step and vs baseline, Newey-West
variance (lag 7), normal p-value, Holm correction across the 4 nested comparisons.
Outputs: results/212_screening_metrics.csv, results/212_screening_dm.csv,
data/processed/212_screening_predictions.parquet.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"
RESULTS = ROOT / "results"
HOLDOUT_DAYS = 365
EVAL_DAYS = 540
REFIT_DAYS = 30
MIN_TRAIN = 365
NW_LAG = 7
CUTOFF_RULE = "headline_london_D0"
LABEL = "screening_development_only_not_headline"

BASE = ["cost_lag14_gbp", "cost_lag21_gbp", "cost_lag14_7d_mean_gbp", "wind_forecast_mean_mw", "wind_forecast_peak_mw",
        "wind_capacity_mean_mw", "availability_total_mw", "day_of_week", "month_sin", "month_cos"]
F207 = ["d3_elexon_bm_cost_gbp", "d3_elexon_bm_cost_7d_sum"]
F208 = ["lag14_cost_constraint_total", "lag14_cost_thermal", "lag14_cost_constraint_total_7d"]
F209 = ["d3_ssp_mean", "d3_sbp_max", "d3_ssp_std", "d3_niv_sum_mwh", "d3_niv_abs_mean_mwh", "d3_ssp_mean_7d"]
F210 = ["wind_da_earliest_mw", "wind_da_error_d1_mw", "d1_fuel_mw_CCGT", "d1_fuel_wind_share"]
SETS = {"F1_lag14": BASE, "+207": BASE + F207, "+207+208": BASE + F207 + F208,
        "+207+208+209": BASE + F207 + F208 + F209, "+207+208+209+210": BASE + F207 + F208 + F209 + F210}


def lag_by_date(frame: pd.DataFrame, col: str, days: int) -> pd.Series:
    s = frame.set_index("date")[col]
    return frame["date"].map(s.rename(lambda d: d + pd.Timedelta(days=days)))


def external(name: str, cols: list[str]) -> pd.DataFrame:
    ext = pd.read_parquet(EXT / f"{name}.parquet")
    used = ext.dropna(subset=["source_available_at_utc"])
    assert (used["source_available_at_utc"] < used["cutoff_utc"]).all(), f"{name} breaks the as-of rule"
    assert (ext["cutoff_rule"] == CUTOFF_RULE).all(), f"{name} cutoff_rule mismatch"
    ext["date"] = pd.to_datetime(ext["delivery_date"]).dt.normalize()
    return ext[["date"] + cols].drop_duplicates("date")


def build(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["cost_lag14_gbp"] = lag_by_date(df, "neso_daily_cost_gbp", 14)
    df["cost_lag21_gbp"] = lag_by_date(df, "neso_daily_cost_gbp", 21)
    roll = df.set_index("date")["neso_daily_cost_gbp"].asfreq("D").rolling(7, min_periods=5).mean()
    df["cost_lag14_7d_mean_gbp"] = df["date"].map(roll.rename(lambda d: d + pd.Timedelta(days=14)))
    for name, cols in [("elexon_bm_cost", F207), ("neso_constraint_breakdown", F208),
                       ("elexon_system_prices", F209), ("elexon_fuel_and_wind", F210)]:
        df = df.merge(external(name, cols), on="date", how="left")
    return df


def split(df: pd.DataFrame):
    usable = df.loc[df["is_feature_complete"] & df["neso_daily_cost_gbp"].notna()].sort_values("date").reset_index(drop=True)
    holdout_start = usable.iloc[-HOLDOUT_DAYS]["date"]
    dev = usable.loc[usable["date"] < holdout_start].reset_index(drop=True)
    assert dev["date"].max() < holdout_start
    return dev, holdout_start


def model():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)


def rolling_origin(dev: pd.DataFrame, sets: dict) -> pd.DataFrame:
    eval_rows = dev.iloc[-EVAL_DAYS:]
    out = eval_rows[["date", "neso_daily_cost_gbp", "cost_lag14_gbp"]].rename(columns={"neso_daily_cost_gbp": "actual", "cost_lag14_gbp": "naive_lag14"}).copy()
    for name, cols in sets.items():
        preds = pd.Series(np.nan, index=eval_rows.index)
        for start in range(0, len(eval_rows), REFIT_DAYS):
            block = eval_rows.iloc[start:start + REFIT_DAYS]
            train = dev.loc[dev["date"] < block["date"].min()].dropna(subset=["neso_daily_cost_gbp"])
            if len(train) < MIN_TRAIN:
                continue
            m = model().fit(train[cols].to_numpy(float), train["neso_daily_cost_gbp"].to_numpy(float))
            preds.loc[block.index] = m.predict(block[cols].to_numpy(float))
        out[name] = preds
    return out.dropna()


def dm_test(e_a: np.ndarray, e_b: np.ndarray, lag: int = NW_LAG) -> tuple[float, float]:
    """DM on squared errors; positive stat means model b has lower loss than a."""
    d = e_a ** 2 - e_b ** 2
    n = len(d)
    dc = d - d.mean()
    var = (dc @ dc) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / math.sqrt(var / n) if var > 0 else 0.0
    p = math.erfc(abs(stat) / math.sqrt(2))
    return stat, p


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def evaluate(pred: pd.DataFrame, sets: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = []
    for name in ["naive_lag14"] + list(sets):
        err = pred["actual"] - pred[name]
        metrics.append({"model": name, "mae_gbp": err.abs().mean(), "rmse_gbp": math.sqrt((err ** 2).mean()), "n_days": len(err)})
    names = list(sets)
    rows = []
    for prev, cur in zip(names[:-1], names[1:]):
        for ref in dict.fromkeys([prev, names[0]]):
            stat, p = dm_test((pred["actual"] - pred[ref]).to_numpy(), (pred["actual"] - pred[cur]).to_numpy())
            rows.append({"model": cur, "reference": ref, "dm_stat": stat, "p_value": p})
    dm = pd.DataFrame(rows)
    dm["p_holm"] = np.nan
    base_mask = dm["reference"] == names[0]
    dm.loc[base_mask, "p_holm"] = holm(dm.loc[base_mask, "p_value"].tolist())
    step_mask = ~base_mask | (dm["model"] == names[1])
    step_idx = dm.loc[step_mask].drop_duplicates("model").index
    dm.loc[step_idx, "p_holm_step"] = holm(dm.loc[step_idx, "p_value"].tolist())
    metrics = pd.DataFrame(metrics).assign(cutoff_rule=CUTOFF_RULE, label=LABEL)
    dm = dm.assign(cutoff_rule=CUTOFF_RULE, label=LABEL)
    return metrics, dm


def main() -> None:
    df = build(pd.read_parquet(PROC / "neso_daily_features.parquet"))
    dev, holdout_start = split(df)
    pred = rolling_origin(dev, SETS)
    assert pred["date"].max() < holdout_start
    metrics, dm = evaluate(pred, SETS)
    meta = {"holdout_start": str(holdout_start.date()), "eval_start": str(pred["date"].min().date()), "eval_end": str(pred["date"].max().date())}
    metrics = metrics.assign(**meta)
    RESULTS.mkdir(exist_ok=True)
    metrics.to_csv(RESULTS / "212_screening_metrics.csv", index=False)
    dm.assign(**meta).to_csv(RESULTS / "212_screening_dm.csv", index=False)
    pred.assign(cutoff_rule=CUTOFF_RULE, label=LABEL).to_parquet(PROC / "212_screening_predictions.parquet", index=False)
    coverage = {name: float(dev.loc[dev["date"] >= pred["date"].min(), cols].notna().all(axis=1).mean()) for name, cols in [("207", F207), ("208", F208), ("209", F209), ("210", F210)]}
    print(meta, "feature coverage in eval window:", {k: round(v, 3) for k, v in coverage.items()})
    print(metrics.round(0).to_string(index=False))
    print(dm.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
