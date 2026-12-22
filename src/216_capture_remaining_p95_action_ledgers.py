"""Resumably capture post-event Elexon action ledgers for all p95 spike periods."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "action_ledger"
RESULTS = ROOT / "results"


def load_ledger_module():
    path = ROOT / "src" / "177_audit_historical_action_ledger.py"
    spec = importlib.util.spec_from_file_location("action_ledger", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def p95_cases() -> pd.DataFrame:
    labels = pd.read_parquet(PROCESSED / "178_spike_target_audit_labels_development.parquet")
    cases = labels.loc[labels["proxy_spike_p95"].astype(bool), ["settlementDate", "settlementPeriod"]].copy()
    cases["settlementDate"] = pd.to_datetime(cases["settlementDate"])
    return cases.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)


def raw_path(date: str, period: int) -> Path:
    return RAW / f"action_ledger_{date}_sp{period:02d}.json"


def capture_case(case: pd.Series, attempts: int = 3) -> dict:
    date = pd.Timestamp(case["settlementDate"]).strftime("%Y-%m-%d")
    period = int(case["settlementPeriod"])
    path = raw_path(date, period)
    if path.exists():
        return {"settlementDate": date, "settlementPeriod": period, "status": "already_captured", "error": ""}
    ledger = load_ledger_module()
    for attempt in range(1, attempts + 1):
        try:
            ledger.capture(date, period)
            return {"settlementDate": date, "settlementPeriod": period, "status": "captured", "error": ""}
        except Exception as exc:  # API errors are recorded and can be retried later.
            if attempt == attempts:
                return {"settlementDate": date, "settlementPeriod": period, "status": "failed", "error": str(exc)}
            time.sleep(attempt)
    raise AssertionError("unreachable")


def save_progress(rows: list[dict]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "216_p95_action_ledger_capture_audit.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cases = p95_cases()
    if args.limit is not None:
        cases = cases.head(args.limit)
    rows = []
    for index, (_, case) in enumerate(cases.iterrows(), start=1):
        rows.append(capture_case(case))
        if index % 10 == 0 or index == len(cases):
            save_progress(rows)
            counts = pd.Series([row["status"] for row in rows]).value_counts().to_dict()
            print(f"{index}/{len(cases)} {counts}")
        time.sleep(0.1)
    save_progress(rows)


if __name__ == "__main__":
    main()
