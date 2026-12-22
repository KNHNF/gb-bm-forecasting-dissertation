"""Audit whether selected Elexon settlement-period forecasts are usable at h=48."""
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
SOURCES = {
    "dgws_wind_solar": {
        "path": "/forecast/generation/wind-and-solar/day-ahead",
        "params": {"from": "2025-01-02", "to": "2025-01-05", "processType": "day ahead"},
    },
    "dag_aggregate_generation": {
        "path": "/forecast/generation/day-ahead",
        "params": {"from": "2025-01-02", "to": "2025-01-05"},
    },
    "lolp_derated_margin": {
        "path": "/forecast/system/loss-of-load",
        "params": {"from": "2025-01-02", "to": "2025-01-05"},
    },
}


def audit_source(name: str, config: dict[str, object]) -> dict[str, object]:
    response = requests.get(
        f"{BASE}{config['path']}", params={**config["params"], "format": "json"}, timeout=60
    )
    response.raise_for_status()
    data = pd.DataFrame(response.json().get("data", []))
    if data.empty or "publishTime" not in data or "settlementDate" not in data:
        return {"source": name, "path": config["path"], "rows": len(data), "status": "fail schema"}
    data["publishTime"] = pd.to_datetime(data["publishTime"], utc=True)
    delivery = pd.to_datetime(data["settlementDate"], utc=True)
    data["h48_cutoff"] = delivery - pd.Timedelta(days=1)
    admissible = data["publishTime"] <= data["h48_cutoff"]
    return {
        "source": name,
        "path": config["path"],
        "rows": len(data),
        "delivery_start": data["settlementDate"].min(),
        "delivery_end": data["settlementDate"].max(),
        "earliest_publish_time": data["publishTime"].min().isoformat(),
        "latest_publish_time": data["publishTime"].max().isoformat(),
        "h48_admissible_rows": int(admissible.sum()),
        "h48_admissible_share": float(admissible.mean()),
        "status": "pass h=48 timing" if admissible.any() else "reject for h=48, retain for shorter-horizon audit",
    }


def main() -> None:
    results = [audit_source(name, config) for name, config in SOURCES.items()]
    output = pd.DataFrame(results)
    output.to_csv(RESULTS / "151_settlement_period_h48_source_audit.csv", index=False)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
