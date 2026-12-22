"""Check how much the UTC half-hour numbering of raw demand and generation mix matters.

The raw demand_outturn and generation_mix files number half-hours from 00:00 UTC, while
system prices use official settlement periods (period 1 starts at local midnight, 23:00 UTC
the day before in British Summer Time). This script re-keys the raw files to official
periods, rebuilds the feature table in memory with the same functions as 04_build_features.py,
and fits the h=48 XGBoost on both versions over the same test days. It writes nothing to
data/processed and does not replace any pipeline output.

Run: python scripts/check_settlement_alignment.py [--days 120]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, SRC / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rekey(df: pd.DataFrame) -> pd.DataFrame:
    """Turn (UTC date, UTC half-hour index) into (official settlement date, official period)."""
    utc = pd.to_datetime(df["settlementDate"], utc=True) + pd.to_timedelta((df["settlementPeriod"] - 1) * 30, unit="m")
    local = utc.dt.tz_convert("Europe/London")
    elapsed = (utc - local.dt.normalize()).dt.total_seconds()
    out = df.copy()
    out["settlementDate"] = local.dt.strftime("%Y-%m-%d")
    out["settlementPeriod"] = (elapsed // 1800).astype(int) + 1
    return out


def build(feat, sp, demand, mix) -> pd.DataFrame:
    df = feat.merge(sp, demand, mix)
    df = feat.clean(df)
    df = feat.add_calendar(df)
    df = feat.add_wind_mw(df)
    df = feat.add_lags(df)
    return df.dropna(subset=[c for c in df.columns if "_lag" in c or "_roll" in c])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120, help="test days from the start of the test period")
    args = ap.parse_args()

    feat = load("features_mod", "04_build_features.py")
    xgb = load("xgb_mod", "06_xgboost_model.py")
    lear = xgb.lear

    sp, demand, mix = feat.load_system_prices(), feat.load_demand(), feat.load_generation_mix()
    original = build(feat, sp, demand, mix)
    aligned = build(feat, sp, rekey(demand), rekey(mix))

    both = original.merge(aligned, on=["settlementDate", "settlementPeriod"], suffixes=("_old", "_new"))
    changed = (both["demand_mw_old"] != both["demand_mw_new"]).sum()
    print(f"rows: original {len(original):,}, aligned {len(aligned):,}, common {len(both):,}")
    print(f"rows where demand_mw differs after re-keying: {changed:,} ({changed / len(both):.1%})")

    results = {}
    for label, table in (("original", original), ("aligned", aligned)):
        features = lear.admissible_features(table, 48)
        preds = xgb.run_xgb(table, features, 48, max_days=args.days)
        results[label] = preds.set_index(["settlementDate", "settlementPeriod"])

    common = results["original"].index.intersection(results["aligned"].index)
    print(f"\nscored periods in common: {len(common):,}")
    for label in ("original", "aligned"):
        r = results[label].loc[common]
        err = r["pred_xgb"] - r[lear.TARGET]
        print(f"{label:9s} MAE {err.abs().mean():,.0f}  RMSE {np.sqrt((err ** 2).mean()):,.0f}")
    diff = (results["original"].loc[common, "pred_xgb"] - results["aligned"].loc[common, "pred_xgb"]).abs()
    print(f"mean absolute difference between the two forecasts: {diff.mean():,.0f}")


if __name__ == "__main__":
    main()
