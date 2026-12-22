"""Export a small public settlement-price practice table."""

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/features.parquet"
OUT = ROOT / "data/derived/bmrs_practice_2024-01.csv"
COLUMNS = ["settlementDate", "settlementPeriod", "systemBuyPrice", "systemSellPrice", "netImbalanceVolume"]


def main():
    frame = pd.read_parquet(SOURCE, columns=COLUMNS)
    frame["settlementDate"] = pd.to_datetime(frame.settlementDate).dt.date
    frame = frame.loc[frame.settlementDate.astype(str).between("2024-01-15", "2024-01-21"), COLUMNS]
    if frame.duplicated(["settlementDate", "settlementPeriod"]).any():
        raise ValueError("Duplicate settlement period")
    if frame.empty:
        raise ValueError("No rows in selected week")
    OUT.parent.mkdir(exist_ok=True)
    frame.sort_values(["settlementDate", "settlementPeriod"]).to_csv(OUT, index=False)
    print(f"rows={len(frame)} sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()} output={OUT}")


if __name__ == "__main__":
    main()
