"""Regime- and spike-conditional error analysis on the common sample.

Stratifies out-of-sample errors from scripts 05-08 by wind quantile,
demand quantile, day-of-week and spike status (top decile of actual cost).
Also formalises the per-SP vs daily-aggregate ranking story.

No retraining: inner-joins the three h=48 prediction files exactly as
08_model_comparison.py, merges realised wind/demand from features.parquet,
and writes summary CSVs plus markdown-friendly tables.

Inputs:  data/processed/predictions_{lear,xgb,lstm}_h48.parquet
         data/processed/features.parquet
Outputs: results/11_regime_spike_analysis.csv
         results/11_daily_vs_sp_summary.csv
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "lear_baseline", Path(__file__).parent / "05_lear_baseline.py")
lear = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lear)

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TARGET = lear.TARGET
KEY = ["settlementDate", "settlementPeriod"]
MODELS = {"lear": "pred_lear", "xgb": "pred_xgb", "lstm": "pred_lstm"}
FEATURE_COLS = ["wind_mw", "demand_mw", "day_of_week"]


def load_common(horizon: int, lstm_suffix: str = "") -> pd.DataFrame:
    """Inner-join model predictions on the same rows as script 08."""
    frames = []
    for name, col in MODELS.items():
        sfx = lstm_suffix if name == "lstm" else ""
        p = PROC / f"predictions_{name}_h{horizon}{sfx}.parquet"
        d = pd.read_parquet(p)
        keep = KEY + [col] + ([TARGET, "bench_lag48"] if not frames else [])
        frames.append(d[keep])
        print(f"{name:5s}: {len(d):,} rows from {p.name}")

    common = frames[0]
    for f in frames[1:]:
        common = common.merge(f, on=KEY, how="inner")
    common = common.dropna(subset=["bench_lag48"])
    print(f"common sample: {len(common):,} SPs "
          f"({common['settlementDate'].nunique()} days)")
    return common


def attach_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.read_parquet(PROC / "features.parquet", columns=KEY + FEATURE_COLS)
    out = df.merge(feats, on=KEY, how="left")
    missing = out[FEATURE_COLS].isna().any(axis=1).sum()
    if missing:
        print(f"warning: {missing:,} rows missing wind/demand features (dropped)")
        out = out.dropna(subset=FEATURE_COLS)
    return out


def _stratum_metrics(y: np.ndarray, preds: dict[str, np.ndarray],
                     ref_name: str = "naive_lag48") -> pd.DataFrame:
    ref_mae = np.mean(np.abs(y - preds[ref_name]))
    rows = []
    for name, y_hat in preds.items():
        err = y - y_hat
        rows.append({
            "model": name,
            "n": len(y),
            "MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "rMAE_vs_naive_lag48": np.mean(np.abs(err)) / ref_mae,
        })
    return pd.DataFrame(rows)


def quintile_labels(series: pd.Series) -> pd.Series:
    """Quintile bins with readable labels (handles duplicate edges)."""
    labels = [f"Q{i}" for i in range(1, 6)]
    try:
        return pd.qcut(series, 5, labels=labels, duplicates="drop")
    except ValueError:
        # too few unique values; fall back to tertiles
        n = min(3, series.nunique())
        return pd.qcut(series, n, labels=[f"Q{i}" for i in range(1, n + 1)],
                       duplicates="drop")


def stratify(df: pd.DataFrame, stratum_type: str,
             labels: pd.Series) -> pd.DataFrame:
    parts = []
    for label, grp in df.groupby(labels, observed=True):
        y_g = grp[TARGET].to_numpy()
        p_g = {m: grp[c].to_numpy() for m, c in MODELS.items()}
        p_g["naive_lag48"] = grp["bench_lag48"].to_numpy()
        block = _stratum_metrics(y_g, p_g)
        block.insert(0, "stratum", str(label))
        block.insert(0, "stratum_type", stratum_type)
        parts.append(block)
    return pd.concat(parts, ignore_index=True)


def spike_strata(df: pd.DataFrame) -> pd.DataFrame:
    thr = np.quantile(df[TARGET], lear.SPIKE_QUANTILE)
    df = df.copy()
    df["_spike_bin"] = np.where(df[TARGET] >= thr, "spike_top10pct", "non_spike")
    print(f"spike threshold: GBP {thr:,.0f}/SP")
    return stratify(df, "spike_status", df["_spike_bin"])


def daily_vs_sp_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Formalise per-SP vs daily ranking and improvement gaps."""
    y = df[TARGET].to_numpy()
    series = {m: df[c].to_numpy() for m, c in MODELS.items()}
    series["naive_lag48"] = df["bench_lag48"].to_numpy()

    per_sp = lear._metrics_block(y, series, "naive_lag48")
    per_sp["level"] = "per_SP"

    agg = {"actual": (TARGET, "sum")}
    agg.update({m: (c, "sum") for m, c in MODELS.items()})
    agg["naive_lag48"] = ("bench_lag48", "sum")
    daily = df.groupby("settlementDate").agg(**agg)
    yd = daily["actual"].to_numpy()
    series_d = {k: daily[k].to_numpy() for k in series}
    per_day = lear._metrics_block(yd, series_d, "naive_lag48")
    per_day["level"] = "per_day"

    combined = pd.concat([per_sp, per_day], ignore_index=True)
    combined["rank_vs_lag48"] = combined.groupby("level")["rMAE_vs_naive_lag48"].rank()

    # gap: how much rMAE improves from SP to daily (negative = better at daily)
    pivot = combined.pivot(index="model", columns="level", values="rMAE_vs_naive_lag48")
    pivot = pivot.reset_index()
    pivot["rMAE_daily_minus_SP"] = pivot["per_day"] - pivot["per_SP"]
    pivot["MAE_per_SP"] = combined.loc[combined["level"] == "per_SP"].set_index(
        "model")["MAE"].reindex(pivot["model"]).values
    pivot["MAE_per_day"] = combined.loc[combined["level"] == "per_day"].set_index(
        "model")["MAE"].reindex(pivot["model"]).values
    pivot["n_SP"] = len(df)
    pivot["n_days"] = df["settlementDate"].nunique()
    return pivot


def print_md_table(df: pd.DataFrame, title: str, float_cols: list[str] | None = None):
    float_cols = float_cols or ["MAE", "RMSE", "rMAE_vs_naive_lag48"]
    print(f"\n### {title}\n")
    cols = list(df.columns)
    print("| " + " | ".join(cols) + " |")
    print("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in float_cols and isinstance(v, (float, np.floating)):
                cells.append(f"{v:,.0f}" if c == "MAE" or c == "RMSE" else f"{v:.3f}")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:,.3f}")
            else:
                cells.append(str(v))
        print("| " + " | ".join(cells) + " |")


def main(horizon: int = 48, lstm_suffix: str = ""):
    RESULTS.mkdir(parents=True, exist_ok=True)

    df = load_common(horizon, lstm_suffix)
    df = attach_features(df)

    df["wind_quintile"] = quintile_labels(df["wind_mw"])
    df["demand_quintile"] = quintile_labels(df["demand_mw"])
    dow_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu",
                 4: "Fri", 5: "Sat", 6: "Sun"}
    df["dow_name"] = df["day_of_week"].map(dow_names)

    parts = [
        stratify(df, "wind_quintile", df["wind_quintile"]),
        stratify(df, "demand_quintile", df["demand_quintile"]),
        stratify(df, "day_of_week", df["dow_name"]),
        spike_strata(df),
    ]
    regime = pd.concat(parts, ignore_index=True)
    regime_path = RESULTS / "11_regime_spike_analysis.csv"
    regime.to_csv(regime_path, index=False)

    daily_path = RESULTS / "11_daily_vs_sp_summary.csv"
    daily_summary = daily_vs_sp_summary(df)
    daily_summary.to_csv(daily_path, index=False)

    # headline markdown tables (models only, xgb focus for dissertation)
    model_only = regime[regime["model"].isin(MODELS.keys())]

    for stype in ["wind_quintile", "demand_quintile", "day_of_week", "spike_status"]:
        sub = model_only[model_only["stratum_type"] == stype]
        if sub.empty:
            continue
        show = sub.pivot_table(
            index=["stratum_type", "stratum"], columns="model",
            values="rMAE_vs_naive_lag48").reset_index()
        print_md_table(show, f"{stype}: rMAE vs naive_lag48 by stratum")

    print_md_table(
        daily_summary[["model", "MAE_per_SP", "MAE_per_day",
                       "per_SP", "per_day", "rMAE_daily_minus_SP"]],
        "Daily vs SP summary (rMAE = ratio vs naive_lag48)",
        float_cols=["MAE_per_SP", "MAE_per_day", "per_SP", "per_day",
                    "rMAE_daily_minus_SP"],
    )

    # xgb spike vs non-spike headline
    xgb_spike = model_only[(model_only["model"] == "xgb")
                           & (model_only["stratum_type"] == "spike_status")]
    if not xgb_spike.empty:
        print("\n**XGBoost headline (spike vs non-spike):**")
        for _, r in xgb_spike.iterrows():
            print(f"  {r['stratum']}: MAE GBP {r['MAE']:,.0f}, "
                  f"rMAE {r['rMAE_vs_naive_lag48']:.3f} (n={r['n']:,})")

    print(f"\nSaved {regime_path}")
    print(f"Saved {daily_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=48, choices=[1, 48])
    ap.add_argument("--lstm-suffix", default="")
    args = ap.parse_args()
    main(args.horizon, args.lstm_suffix)
