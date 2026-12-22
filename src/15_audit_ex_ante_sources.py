"""Write the source-availability gate for the daily NESO extension."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "15_ex_ante_source_ledger.csv"


SOURCES = [
    {
        "feature_family": "day_ahead_wind",
        "source": "NESO Day Ahead Wind Forecast",
        "official_url": "https://www.neso.energy/data-portal/day-ahead-wind-forecast",
        "historical_status": "permitted_audited",
        "known_availability": "published daily between 09:00 and 09:15",
        "evidence": "audit 16 retained 131,128 rows published before the target date",
        "action": "use the leakage-filtered daily table through 2026-04-23",
    },
    {
        "feature_family": "embedded_wind_solar",
        "source": "NESO Embedded Solar and Wind Forecast Archive",
        "official_url": "https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts",
        "historical_status": "candidate",
        "known_availability": "forecast timestamp field is documented",
        "evidence": "NESO archive describes 0-14 day-ahead forecast publications",
        "action": "enumerate annual archives before accepting coverage",
    },
    {
        "feature_family": "generation_availability",
        "source": "Elexon FOU2T14D archive",
        "official_url": "https://bmrs.elexon.co.uk/api-documentation",
        "historical_status": "permitted_from_2021_04",
        "known_availability": "latest publish strictly before forecast date",
        "evidence": "existing src/09_fetch_fou2t14d_history.py enforces publishTime < forecastDate",
        "action": "use existing wide archive; report its 2021-04 start",
    },
    {
        "feature_family": "day_ahead_demand",
        "source": "Elexon demand day-ahead endpoint",
        "official_url": "https://bmrs.elexon.co.uk/api-documentation/endpoint/forecast/demand/day-ahead/latest",
        "historical_status": "rejected_pending_archive",
        "known_availability": "endpoint documentation describes historic view",
        "evidence": "local pipeline tests found date parameters live-only for the needed historic archive",
        "action": "exclude until an immutable publish-time archive is obtained",
    },
    {
        "feature_family": "interconnector_flow",
        "source": "Elexon FUELINST interconnector flow",
        "official_url": "https://bmrs.elexon.co.uk/api-documentation/endpoint/generation/outturn/interconnectors",
        "historical_status": "rejected_outturn",
        "known_availability": "historic half-hourly outturn",
        "evidence": "official endpoint describes realised generation outturn flows",
        "action": "do not use as a day-ahead feature; seek an archived forecast or nomination source",
    },
]


def main() -> None:
    ledger = pd.DataFrame(SOURCES)
    ledger.to_csv(OUT, index=False)
    print(ledger[["feature_family", "historical_status", "action"]].to_string(index=False))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
