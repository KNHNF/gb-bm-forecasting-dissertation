"""Audit post-event Elexon price stacks for fixed spike-case ledger entries.

This reports price formation evidence, not a causal diagnosis of why the
System Operator took an action.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "price_stacks"
RESULTS = ROOT / "results"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"


def fetch_stack(side: str, date: str, period: int) -> list[dict]:
    response = requests.get(
        f"{BASE}/balancing/settlement/stack/all/{side}/{date}/{period}",
        params={"format": "json"}, timeout=60,
    )
    response.raise_for_status()
    return response.json().get("data", [])


def load_or_capture(date: str, period: int) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"price_stacks_{date}_sp{period:02d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    payload = {
        "settlementDate": date,
        "settlementPeriod": period,
        "source": "Elexon BMRS v1 ISPSTACK",
        "offer_stack": fetch_stack("offer", date, period),
        "bid_stack": fetch_stack("bid", date, period),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_or_capture_system_prices(date: str) -> pd.DataFrame:
    path = RAW / f"system_prices_{date}.json"
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))["data"]
    else:
        response = requests.get(
            f"{BASE}/balancing/settlement/system-prices/{date}",
            params={"format": "json"}, timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rows = payload.get("data", [])
    return pd.DataFrame(rows)


def stack_metrics(rows: list[dict]) -> dict:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {
            "stack_rows": 0, "stack_final_volume_mwh": 0.0,
            "stack_final_cost_gbp": 0.0, "stack_terminal_final_price_gbp_mwh": np.nan,
            "stack_calculated_price_gbp_mwh": np.nan,
            "stack_so_volume_share": np.nan, "stack_top_three_cost_share": np.nan,
        }
    volume = pd.to_numeric(frame["tlmAdjustedVolume"], errors="coerce").fillna(0.0).abs()
    signed_cost = pd.to_numeric(frame["tlmAdjustedCost"], errors="coerce").fillna(0.0)
    cost = signed_cost.abs()
    active = volume.gt(0)
    active_cost = cost[active]
    return {
        "stack_rows": len(frame),
        "stack_final_volume_mwh": float(volume.sum()),
        "stack_final_cost_gbp": float(signed_cost.sum()),
        "stack_terminal_final_price_gbp_mwh": float(frame.loc[active, "finalPrice"].max()) if active.any() else np.nan,
        "stack_calculated_price_gbp_mwh": float(cost.sum() / volume.sum()) if volume.sum() else np.nan,
        "stack_so_volume_share": float(volume[frame["soFlag"].fillna(False)].sum() / volume.sum()) if volume.sum() else np.nan,
        "stack_top_three_cost_share": float(active_cost.nlargest(3).sum() / active_cost.sum()) if active_cost.sum() else np.nan,
    }


def classify(row: pd.Series) -> str:
    if pd.isna(row["relevant_stack_calculated_price_gbp_mwh"]):
        return "no_active_relevant_stack"
    if abs(row["relevant_stack_calculated_price_gbp_mwh"] - row["system_price_gbp_mwh"]) > 0.01:
        return "stack_price_mismatch_review"
    if row["relevant_stack_so_volume_share"] >= 0.5:
        return "system_action_heavy_price_stack"
    if row["relevant_stack_top_three_cost_share"] >= 0.8:
        return "concentrated_price_stack"
    return "distributed_price_stack"


def audit_case(case: pd.Series, payload: dict, price_record: pd.Series) -> dict:
    offer = stack_metrics(payload["offer_stack"])
    bid = stack_metrics(payload["bid_stack"])
    system_short = float(case["netImbalanceVolume"]) >= 0
    relevant_side = "offer" if system_short else "bid"
    relevant = offer if system_short else bid
    system_price = float(price_record["systemBuyPrice"] if system_short else price_record["systemSellPrice"])
    price_adjustment = float(price_record["buyPriceAdjustment"] if system_short else price_record["sellPriceAdjustment"])
    row = {
        "settlementDate": case["settlementDate"],
        "settlementPeriod": int(case["settlementPeriod"]),
        "net_imbalance_mwh": case["netImbalanceVolume"],
        "system_direction": "short_offer_stack" if system_short else "long_bid_stack",
        "system_price_gbp_mwh": system_price,
        "relevant_price_adjustment_gbp_mwh": price_adjustment,
        "relevant_pre_adjustment_price_gbp_mwh": system_price - price_adjustment,
        "relevant_stack_terminal_price_gbp_mwh": relevant["stack_terminal_final_price_gbp_mwh"],
        "relevant_stack_calculated_price_gbp_mwh": relevant["stack_calculated_price_gbp_mwh"],
        "relevant_stack_so_volume_share": relevant["stack_so_volume_share"],
        "relevant_stack_top_three_cost_share": relevant["stack_top_three_cost_share"],
        "two_sided_acceptance": bool(abs(case["accepted_offer_volume_mwh"]) > 0.01 and abs(case["accepted_bid_volume_mwh"]) > 0.01),
    }
    for prefix, values in [("offer", offer), ("bid", bid)]:
        row.update({f"{prefix}_{key}": value for key, value in values.items()})
    row["price_formation_class"] = classify(pd.Series({
        **row, "system_price_gbp_mwh": row["relevant_pre_adjustment_price_gbp_mwh"]
    }))
    row["interpretation_limit"] = (
        "The stack identifies records included in the price calculation. It does not identify why NESO took the action or prove a physical constraint."
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all-p95", action="store_true")
    args = parser.parse_args()
    if args.all_p95:
        cases = pd.read_csv(RESULTS / "180_spike_case_atlas_all_p95_periods.csv")
        cases = cases.rename(columns={
            "totalAcceptedOfferVolume": "accepted_offer_volume_mwh",
            "totalAcceptedBidVolume": "accepted_bid_volume_mwh",
        })
    else:
        cases = pd.read_csv(RESULTS / "180_spike_case_atlas_detail_queue.csv")
    if args.limit is not None:
        cases = cases.head(args.limit)
    rows = []
    price_cache: dict[str, pd.DataFrame] = {}
    for _, case in cases.iterrows():
        date = pd.Timestamp(case["settlementDate"]).strftime("%Y-%m-%d")
        if date not in price_cache:
            price_cache[date] = load_or_capture_system_prices(date)
        price_rows = price_cache[date]
        price_record = price_rows.loc[price_rows.settlementPeriod.eq(int(case["settlementPeriod"]))]
        if len(price_record) != 1:
            raise ValueError(f"Expected one DISEBSP row for {date} SP {case['settlementPeriod']}")
        rows.append(audit_case(case, load_or_capture(date, int(case["settlementPeriod"])), price_record.iloc[0]))
    result = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = "182_spike_price_formation_all_p95_audit.csv" if args.all_p95 else "182_spike_price_formation_audit.csv"
    result.to_csv(RESULTS / output, index=False)
    if args.all_p95:
        context = cases.merge(
            result, on=["settlementDate", "settlementPeriod"], how="left",
            validate="one_to_one", suffixes=("_case", ""),
        )
        context.to_csv(RESULTS / "182_spike_price_formation_all_p95_context.csv", index=False)
    print(result[["settlementDate", "settlementPeriod", "system_direction", "system_price_gbp_mwh", "relevant_stack_terminal_price_gbp_mwh", "price_formation_class"]].to_string(index=False))


if __name__ == "__main__":
    main()
