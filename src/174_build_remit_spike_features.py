"""Build pre-specified REMIT features for the two-hour spike study.

Each row represents information known two hours before a settlement period.
The source cache is immutable and `active_overlap` selects the latest
cut-off-eligible revision for each REMIT message thread.
"""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def add_predeclared_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add non-target-derived feature transforms to a cut-off-safe table."""
    out = frame.sort_values(["settlementDate", "settlementPeriod"]).copy()
    required = {
        "active_notice_count", "active_asset_count", "same_asset_extra_notices",
        "unavailable_mw_capped",
    }
    missing = required.difference(out.columns)
    if missing:
        raise ValueError(f"Missing REMIT source columns: {sorted(missing)}")
    out["unavailable_mw_change_30m"] = out["unavailable_mw_capped"].diff().fillna(0.0)
    out["unavailable_mw_increase_30m"] = out["unavailable_mw_change_30m"].clip(lower=0.0)
    out["unavailable_mw_decrease_30m"] = (-out["unavailable_mw_change_30m"]).clip(lower=0.0)
    out["active_notice_change_30m"] = out["active_notice_count"].diff().fillna(0).astype(int)
    return out


def paths(start: str, end: str) -> tuple[Path, Path, Path]:
    label = f"{pd.Timestamp(start).year}_{pd.Timestamp(end).year}"
    return (
        PROCESSED / f"remit_intraday_{label}_coverage.parquet",
        PROCESSED / f"remit_intraday_{label}_spike_features.parquet",
        RESULTS / f"174_remit_spike_feature_{label}_audit.csv",
    )


def main(start: str, end: str) -> None:
    input_path, output_path, audit_path = paths(start, end)
    frame = pd.read_parquet(input_path)
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    out = add_predeclared_features(frame)
    out.to_parquet(output_path, index=False)
    audit = pd.DataFrame([{
        "periods": len(out),
        "periods_with_active_notices": int(out.active_notice_count.gt(0).sum()),
        "periods_with_mw_increase": int(out.unavailable_mw_increase_30m.gt(0).sum()),
        "max_mw_increase_30m": float(out.unavailable_mw_increase_30m.max()),
        "feature_rule": "only two-hour-cut-off REMIT state and its 30-minute change",
    }])
    audit.to_csv(audit_path, index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-12-31")
    args = parser.parse_args()
    main(args.start, args.end)
