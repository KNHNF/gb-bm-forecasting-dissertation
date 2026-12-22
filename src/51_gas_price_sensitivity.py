"""Record the availability decision for the NBP day-ahead gas-price sensitivity."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    reason = ("The proposed public EEX NBP spot-history URL for GasSpotHistory_NBP_2025.xlsx did not respond to an unauthenticated HTTPS request. No alternate source was substituted because National Gas and ONS public series describe different gas products, not verified NBP day-ahead prices. The NBP feature was not modelled.")
    pd.DataFrame([{"status": "data_source_not_usable", "reason": reason}]).to_csv(RESULTS / "51_gas_price_sensitivity_metrics.csv", index=False)
    pd.DataFrame([{"status": "not_applicable", "reason": reason}]).to_csv(RESULTS / "51_gas_price_sensitivity_dm.csv", index=False)
    (RESULTS / "51_gas_price_sensitivity_summary.md").write_text(reason + "\n", encoding="utf-8")
    print(reason)


if __name__ == "__main__":
    main()
