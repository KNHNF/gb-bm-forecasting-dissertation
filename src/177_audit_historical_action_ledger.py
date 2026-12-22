"""Capture a post-event GB balancing-action ledger for one settlement period.

This is an explanatory case-study tool. It does not create a forecasting
feature because acceptance and cashflow data are published after delivery.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "action_ledger"
RESULTS = ROOT / "results"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"


def get(path: str, params: dict) -> list[dict]:
    response = requests.get(f"{BASE}{path}", params={**params, "format": "json"}, timeout=60)
    response.raise_for_status()
    return response.json().get("data", [])


def ledger_summary(date: str, period: int, market_depth: list[dict],
                   acceptances: list[dict], offers: list[dict], bids: list[dict]) -> dict:
    depth = market_depth[0] if market_depth else {}
    cashflows = offers + bids
    accepted_bmus = {row.get("bmUnit") for row in acceptances if row.get("bmUnit")}
    cashflow_bmus = {row.get("bmUnit") for row in cashflows if row.get("bmUnit")}
    return {
        "settlementDate": date,
        "settlementPeriod": period,
        "indicated_imbalance_mwh": depth.get("indicatedImbalance"),
        "offer_volume_mwh": depth.get("offerVolume"),
        "bid_volume_mwh": depth.get("bidVolume"),
        "accepted_offer_volume_mwh": depth.get("totalAcceptedOfferVolume"),
        "accepted_bid_volume_mwh": depth.get("totalAcceptedBidVolume"),
        "priced_accepted_offer_volume_mwh": depth.get("pricedAcceptedOffersVolume"),
        "priced_accepted_bid_volume_mwh": depth.get("pricedAcceptedBidsVolume"),
        "acceptance_records": len(acceptances),
        "accepted_bmu_count": len(accepted_bmus),
        "cashflow_bmu_count": len(cashflow_bmus),
        "indicative_offer_cashflow_gbp": sum((row.get("totalCashflow") or 0.0) for row in offers),
        "indicative_bid_cashflow_gbp": sum((row.get("totalCashflow") or 0.0) for row in bids),
        "indicative_cashflow_gbp": sum((row.get("totalCashflow") or 0.0) for row in cashflows),
        "lead_parties": "; ".join(sorted({str(row.get("leadPartyName")) for row in cashflows if row.get("leadPartyName")})),
        "interpretation_limit": "Indicative BMU cashflows are an after-the-fact explanatory measure, not NESO total balancing cost or a causal estimate.",
    }


def capture(date: str, period: int) -> tuple[Path, Path]:
    params = {"settlementDate": date, "settlementPeriod": period}
    market_depth = get(f"/balancing/settlement/market-depth/{date}/{period}", {})
    acceptances = get("/balancing/acceptances/all", params)
    offers = get(f"/balancing/settlement/indicative/cashflows/all/offer/{date}/{period}", {})
    bids = get(f"/balancing/settlement/indicative/cashflows/all/bid/{date}/{period}", {})
    payload = {
        "settlementDate": date, "settlementPeriod": period,
        "source": "Elexon BMRS v1", "market_depth": market_depth,
        "acceptances": acceptances, "offer_cashflows": offers, "bid_cashflows": bids,
    }
    RAW.mkdir(parents=True, exist_ok=True)
    raw_path = RAW / f"action_ledger_{date}_sp{period:02d}.json"
    if raw_path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable capture: {raw_path}")
    raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary_path = RESULTS / f"177_action_ledger_{date}_sp{period:02d}_summary.csv"
    pd.DataFrame([ledger_summary(date, period, market_depth, acceptances, offers, bids)]).to_csv(summary_path, index=False)
    return raw_path, summary_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--period", required=True, type=int)
    args = parser.parse_args()
    raw, summary = capture(args.date, args.period)
    print(f"Saved immutable raw capture: {raw}")
    print(pd.read_csv(summary).to_string(index=False))
