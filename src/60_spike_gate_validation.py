"""Validation-only comparison of three ex-ante daily spike gates."""

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CALIB_DAYS = 730
VALID_DAYS = 180
FINAL_RESERVE_DAYS = 180


def main() -> None:
    base = pd.read_parquet(PROC / "features.parquet")
    avail = pd.read_parquet(PROC / "fou2t14d_day_ahead_london.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    avail["settlementDate"] = pd.to_datetime(avail["settlementDate"])
    df = base.merge(avail[["settlementDate", "avail_sum", "avail_CCGT", "avail_NUCLEAR", "avail_WIND"]], on="settlementDate", how="inner")
    daily = df.groupby("settlementDate").agg(
        actual=("approx_cost_gbp", "sum"), lag48=("approx_cost_gbp_lag48", "sum"),
        niv=("netImbalanceVolume_lag48", "sum"), demand=("demand_mw_lag48", "mean"),
        wind=("wind_mw_lag48", "mean"), month=("month", "first"), dow=("day_of_week", "first"),
        avail_sum=("avail_sum", "first"), avail_ccgt=("avail_CCGT", "first"),
        avail_nuclear=("avail_NUCLEAR", "first"), avail_wind=("avail_WIND", "first"),
    ).dropna().sort_index()
    daily["threshold"] = daily["actual"].shift(1).rolling(CALIB_DAYS, min_periods=CALIB_DAYS).quantile(.90)
    daily["spike"] = (daily["actual"] >= daily["threshold"]).astype(int)
    point = pd.read_parquet(PROC / "predictions_fou2t14d_availability_h48_full.parquet")
    point["settlementDate"] = pd.to_datetime(point["settlementDate"])
    point = point.pivot_table(index="settlementDate", columns="model", values="prediction", aggfunc="sum")
    daily = daily.join(point["availability"].rename("xgb")).dropna()
    daily = daily.dropna().copy()
    validation = daily.iloc[-(VALID_DAYS + FINAL_RESERVE_DAYS):-FINAL_RESERVE_DAYS]
    cols = ["lag48", "niv", "demand", "wind", "month", "dow", "avail_sum", "avail_ccgt", "avail_nuclear", "avail_wind"]
    rows = []
    for day, row in validation.iterrows():
        train = daily.loc[daily.index < day].tail(CALIB_DAYS)
        clf = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=.05, subsample=.8,
            colsample_bytree=.8, scale_pos_weight=9, random_state=42, n_jobs=-1, eval_metric="logloss")
        clf.fit(train[cols], train["spike"])
        p = clf.predict_proba(row[cols].to_frame().T)[0, 1]
        history = daily.loc[daily.index < day].tail(90)
        recent_xgb = np.mean(np.abs(history.actual - history.xgb))
        recent_lag = np.mean(np.abs(history.actual - history.lag48))
        weight = recent_lag / (recent_xgb + recent_lag)
        rows.append({"date": day, "actual": row.actual, "xgb": row.xgb, "lag48": row.lag48,
            "risk_probability": p, "hard_switch": row.lag48 if p >= .5 else row.xgb,
            "soft_blend": p * row.lag48 + (1-p) * row.xgb,
            "recent_error_blend": weight * row.xgb + (1-weight) * row.lag48})
    out = pd.DataFrame(rows)
    spike = out.actual >= out.actual.quantile(.90)
    metrics = []
    for subset, label in ((out, "all_days"), (out.loc[spike], "actual_top10pct_days")):
        for method in ("xgb", "lag48", "hard_switch", "soft_blend", "recent_error_blend"):
            e = subset.actual - subset[method]
            metrics.append({"subset": label, "method": method, "MAE": np.abs(e).mean(), "RMSE": np.sqrt(np.mean(e**2)), "n_days": len(subset)})
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "60_spike_gate_validation_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(RESULTS / "60_spike_gate_validation_metrics.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
