"""Create a searchable Layer-0 catalogue from Elexon's published OpenAPI schema."""
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
KEYWORDS = (
    "forecast", "wind", "solar", "demand", "margin", "availability",
    "generation", "interconnector", "remit", "outage", "physical",
    "constraint", "balancing", "reserve", "market-index", "lolp",
)


def main() -> None:
    specification = requests.get(
        "https://data.elexon.co.uk/swagger/v1/swagger.json", timeout=60
    ).json()
    rows = []
    for path, operations in specification["paths"].items():
        if not any(keyword in path.lower() for keyword in KEYWORDS):
            continue
        for method, operation in operations.items():
            if method.lower() not in {"get", "post"}:
                continue
            parameters = operation.get("parameters", [])
            rows.append(
                {
                    "path": path,
                    "method": method.upper(),
                    "summary": operation.get("summary", ""),
                    "operation_id": operation.get("operationId", ""),
                    "parameter_names": ", ".join(
                        parameter.get("name", "") for parameter in parameters
                    ),
                    "candidate_reason": "keyword match only, timing and historic vintage unverified",
                    "documentation": "https://data.elexon.co.uk/swagger/index.html",
                }
            )
    output = pd.DataFrame(rows).sort_values(["path", "method"])
    output.to_csv(RESULTS / "147_elexon_layer0_catalogue.csv", index=False)
    print(f"{len(output)} Elexon candidate operations")


if __name__ == "__main__":
    main()
