"""Build a post-event evidence atlas for historic p95 proxy-cost spike days.

This is an explanatory record. It does not create a forecasting feature or
attribute a market outcome to a company, asset, city, or news event.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "action_ledger"
RESULTS = ROOT / "results"


def load_action_ledger_module():
    path = ROOT / "src" / "177_audit_historical_action_ledger.py"
    spec = importlib.util.spec_from_file_location("action_ledger", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def select_day_peaks(labels: pd.DataFrame, top_days: int | None = None) -> pd.DataFrame:
    """Return one highest-proxy-cost p95 period per day, sorted descending."""
    spikes = labels.loc[labels["proxy_spike_p95"].astype(bool)].copy()
    if spikes.empty:
        return spikes
    spikes["settlementDate"] = pd.to_datetime(spikes["settlementDate"])
    peaks = (
        spikes.sort_values(["settlementDate", "approx_cost_gbp", "settlementPeriod"],
                           ascending=[True, False, True])
        .groupby("settlementDate", as_index=False)
        .head(1)
        .sort_values(["approx_cost_gbp", "settlementDate"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return peaks.head(top_days).copy() if top_days is not None else peaks


def research_query(row: pd.Series) -> str:
    date = pd.Timestamp(row["settlementDate"]).strftime("%Y-%m-%d")
    return f'GB electricity balancing event {date} settlement period {int(row["settlementPeriod"])}'


def load_or_capture_ledger(row: pd.Series, capture_missing: bool) -> dict:
    date = pd.Timestamp(row["settlementDate"]).strftime("%Y-%m-%d")
    period = int(row["settlementPeriod"])
    raw_path = RAW / f"action_ledger_{date}_sp{period:02d}.json"
    ledger = load_action_ledger_module()
    if raw_path.exists():
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    elif capture_missing:
        ledger.capture(date, period)
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        return {"ledger_capture_status": "not_captured"}
    summary = ledger.ledger_summary(
        date, period, payload.get("market_depth", []), payload.get("acceptances", []),
        payload.get("offer_cashflows", []), payload.get("bid_cashflows", []),
    )
    return {"ledger_capture_status": "available", **summary}


def build_atlas(labels: pd.DataFrame, remit: pd.DataFrame | None,
                capture_top_days: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all p95 rows and a fixed one-period-per-day detail queue."""
    all_spikes = labels.loc[labels["proxy_spike_p95"].astype(bool)].copy()
    all_spikes["settlementDate"] = pd.to_datetime(all_spikes["settlementDate"])
    all_spikes["case_type"] = "p95_proxy_cost_period"
    all_spikes["external_context_status"] = "not_researched"
    all_spikes["evidence_limit"] = (
        "Proxy cost is not official NESO balancing cost. Post-event action data explain "
        "recorded market activity only and do not prove a cause."
    )
    if remit is not None:
        key = ["settlementDate", "settlementPeriod"]
        remit = remit.copy()
        remit["settlementDate"] = pd.to_datetime(remit["settlementDate"])
        columns = key + [column for column in [
            "active_notice_count", "active_asset_count", "unavailable_mw_capped",
            "unavailable_mw_increase_30m"
        ] if column in remit]
        all_spikes = all_spikes.merge(remit[columns], on=key, how="left", validate="one_to_one")
    peaks = select_day_peaks(all_spikes)
    peaks["research_query"] = peaks.apply(research_query, axis=1)
    peaks["external_context_status"] = "research_queued"
    peaks["evidence_tier_required"] = "A_or_B_before_C"
    detail = peaks.head(capture_top_days).copy()
    if capture_top_days:
        ledger_rows = [load_or_capture_ledger(row, capture_missing=True) for _, row in detail.iterrows()]
        detail = pd.concat([detail.reset_index(drop=True), pd.DataFrame(ledger_rows)], axis=1)
    return all_spikes.sort_values(["settlementDate", "settlementPeriod"]), detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-top-days", type=int, default=0)
    args = parser.parse_args()
    if args.capture_top_days < 0:
        raise ValueError("--capture-top-days must be zero or greater")
    labels = pd.read_parquet(PROCESSED / "178_spike_target_audit_labels_development.parquet")
    remit_path = PROCESSED / "remit_intraday_2021_2024_spike_features.parquet"
    remit = pd.read_parquet(remit_path) if remit_path.exists() else None
    all_spikes, detail = build_atlas(labels, remit, args.capture_top_days)
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_spikes.to_csv(RESULTS / "180_spike_case_atlas_all_p95_periods.csv", index=False)
    detail.to_csv(RESULTS / "180_spike_case_atlas_detail_queue.csv", index=False)
    queue = select_day_peaks(all_spikes)
    queue["research_query"] = queue.apply(research_query, axis=1)
    queue["evidence_tier_required"] = "A_or_B_before_C"
    queue.to_csv(RESULTS / "180_spike_case_research_queue.csv", index=False)
    print(f"Saved {len(all_spikes)} p95 periods across {all_spikes.settlementDate.nunique()} days")
    print(f"Saved {len(queue)} day-level research cases")
    print(f"Captured or reused {len(detail)} action ledgers")


if __name__ == "__main__":
    main()
