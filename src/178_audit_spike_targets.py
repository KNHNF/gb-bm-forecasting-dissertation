"""Audit development-only settlement-period spike-target rarity and overlap."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CALIBRATION_DAYS = 730
FINAL_HOLDOUT_DAYS = 180
QUANTILES = (0.90, 0.95, 0.99)


def top_two_positive(values: pd.Series) -> pd.Series:
    positive = values.where(values.gt(0))
    return positive.rank(method="first", ascending=False).le(2).fillna(False)


def rolling_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Label each day from its preceding 730 delivery days only."""
    out = frame.copy()
    for q in QUANTILES:
        out[f"proxy_spike_p{int(q * 100)}"] = False
    out["high_abs_imbalance_p95"] = False
    out["high_accepted_volume_p95"] = False
    first_date = out.settlementDate.min()
    for day in pd.DatetimeIndex(out.settlementDate.drop_duplicates()).sort_values():
        history = out.loc[(out.settlementDate >= day - pd.Timedelta(days=CALIBRATION_DAYS)) & (out.settlementDate < day)]
        current = out.settlementDate.eq(day)
        if day < first_date + pd.Timedelta(days=CALIBRATION_DAYS) or history.empty:
            continue
        positive_cost = history.loc[history.approx_cost_gbp.gt(0), "approx_cost_gbp"]
        for q in QUANTILES:
            out.loc[current, f"proxy_spike_p{int(q * 100)}"] = out.loc[current, "approx_cost_gbp"].ge(positive_cost.quantile(q))
        out.loc[current, "high_abs_imbalance_p95"] = out.loc[current, "abs_niv_mwh"].ge(history.abs_niv_mwh.quantile(.95))
        out.loc[current, "high_accepted_volume_p95"] = out.loc[current, "accepted_volume_mwh"].ge(history.accepted_volume_mwh.quantile(.95))
    out["proxy_top_two_per_day"] = out.groupby("settlementDate").approx_cost_gbp.transform(top_two_positive).astype(bool)
    return out


def summary(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    overlap_rows = []
    for name in ["proxy_spike_p90", "proxy_spike_p95", "proxy_spike_p99", "proxy_top_two_per_day"]:
        event = labels[name].astype(bool)
        daily = labels.loc[event].groupby("settlementDate").size()
        rows.append({
            "target": name, "period_events": int(event.sum()), "prevalence": float(event.mean()),
            "event_days": int(event.groupby(labels.settlementDate).any().sum()),
            "max_events_on_one_day": int(daily.max()) if not daily.empty else 0,
            "development_periods": len(labels), "development_days": labels.settlementDate.nunique(),
        })
        for stress in ["high_abs_imbalance_p95", "high_accepted_volume_p95"]:
            signal = labels[stress].astype(bool)
            overlap = event & signal
            union = event | signal
            overlap_rows.append({
                "target": name, "stress_measure": stress,
                "joint_events": int(overlap.sum()),
                "share_of_target_with_stress": float(overlap.sum() / event.sum()) if event.sum() else np.nan,
                "jaccard": float(overlap.sum() / union.sum()) if union.sum() else np.nan,
            })
    return pd.DataFrame(rows), pd.DataFrame(overlap_rows)


def load_development() -> pd.DataFrame:
    frame = pd.read_parquet(PROCESSED / "features.parquet")
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    frame = frame.loc[frame.settlementDate.between("2021-01-01", "2024-12-31")].copy()
    frame["abs_niv_mwh"] = frame.netImbalanceVolume.abs()
    frame["accepted_volume_mwh"] = frame.totalAcceptedOfferVolume.abs() + frame.totalAcceptedBidVolume.abs()
    frame = frame.dropna(subset=["approx_cost_gbp", "abs_niv_mwh", "accepted_volume_mwh"])
    dates = pd.DatetimeIndex(frame.settlementDate.drop_duplicates()).sort_values()
    development_dates = dates[:-FINAL_HOLDOUT_DAYS]
    return frame.loc[frame.settlementDate.isin(development_dates)].sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)


if __name__ == "__main__":
    labels = rolling_labels(load_development())
    labels.to_parquet(PROCESSED / "178_spike_target_audit_labels_development.parquet", index=False)
    targets, overlaps = summary(labels)
    targets.to_csv(RESULTS / "178_spike_target_rarity_development.csv", index=False)
    overlaps.to_csv(RESULTS / "178_spike_target_overlap_development.csv", index=False)
    print(targets.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(overlaps.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
