"""Audit whether NESO operational wind retains historic forecast vintages."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
RESOURCE_ID = "b1ae17c2-cc5e-4254-9bbf-3eddcf30d033"
API = "https://api.neso.energy/api/3/action"


def main() -> None:
    audit_date = datetime.now(timezone.utc).date().isoformat()
    resource = requests.get(f"{API}/resource_show", params={"id": RESOURCE_ID}, timeout=60).json()["result"]
    sql = (
        'SELECT COUNT(*) AS historic_rows, MIN("ForecastDatetime") AS earliest_issue, '
        'MAX("ForecastDatetime") AS latest_issue, MIN("Date") AS earliest_delivery, '
        f'MAX("Date") AS latest_delivery FROM "{RESOURCE_ID}" WHERE "Date" < \'{audit_date}\''
    )
    historic = requests.get(f"{API}/datastore_search_sql?sql={quote(sql)}", timeout=60).json()["result"]["records"][0]
    current = requests.get(
        f"{API}/datastore_search", params={"resource_id": RESOURCE_ID, "limit": 1}, timeout=60
    ).json()["result"]
    fields = ", ".join(field["id"] for field in current["fields"])
    row = {
        "resource_id": RESOURCE_ID,
        "resource_name": resource["name"],
        "resource_last_modified": resource["last_modified"],
        "current_rows": current["total"],
        "historic_delivery_rows": int(historic["historic_rows"]),
        "fields": fields,
        "historic_issue_start": historic["earliest_issue"],
        "historic_issue_end": historic["latest_issue"],
        "status": "pass historic-vintage archive" if int(historic["historic_rows"]) else "reject for historic model selection, retain for prospective trial",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    pd.DataFrame([row]).to_csv(RESULTS / "152_neso_operational_wind_history_audit.csv", index=False)
    print(pd.DataFrame([row]).to_string(index=False))


if __name__ == "__main__":
    main()
