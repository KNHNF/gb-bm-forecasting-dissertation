"""Live adapter: NESO Dynamic Containment 4-day requirement forecast -> manifest fragment.

Selection matches src/197 (development features): for delivery day D use, per Service_Type,
the latest forecast whose Forecast_Created London date is <= D-1 (conservative next-day rule:
a forecast created on C is treated as usable only from the end of London day C).
Live availability evidence is the observed capture time (the record was present in the fetched
payload at that instant), which must itself be before London D0. The rule-based time from src/197
is kept as `rule_available_at_utc` for audit. Supersedes the untested src/253 (left untouched).
"""
import argparse, importlib.util, io, json, urllib.parse
from pathlib import Path
import pandas as pd

_s = importlib.util.spec_from_file_location("lmc", Path(__file__).parent / "254_live_manifest_common.py")
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
SOURCE = "dc_4day"
API = "https://api.neso.energy/api/3/action/datastore_search"
RESOURCE = "d5c3b48a-a0a9-4d57-a02a-ac0af09a6298"
EFA = [f"EFA_{i}" for i in range(1, 7)]
FEATURES = ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max"]


PACKAGE = "https://api.neso.energy/api/3/action/package_show?id=dynamic-containment-4-day-forecast"


def fetch(limit: int = 2000) -> bytes:
    """Datastore first; if it returns no records (it was empty on 19 Oct 2026 after a NESO refresh), the history CSV download of the same resource."""
    q = urllib.parse.urlencode({"resource_id": RESOURCE, "limit": limit, "sort": "_id desc"})
    body = C.http_get(f"{API}?{q}")
    try:
        if json.loads(body)["result"]["records"]:
            return body
    except (KeyError, ValueError):
        pass
    meta = json.loads(C.http_get(PACKAGE))["result"]
    url = next(r["url"] for r in meta["resources"] if r["id"] == RESOURCE)
    return C.http_get(url)


def select(raw: bytes, day):
    d = pd.Timestamp(day).normalize()
    if raw[:1] == b"{":
        f = pd.DataFrame(json.loads(raw)["result"]["records"])
        created_local = pd.to_datetime(f["Forecast_Created"])
    else:
        f = pd.read_csv(io.BytesIO(raw))  # history CSV: older rows are DD/MM/YYYY, recent rows ISO
        created_local = pd.to_datetime(f["Forecast_Created"], format="mixed", dayfirst=True)
    if getattr(created_local.dt, "tz", None) is not None:
        created_local = created_local.dt.tz_convert(C.LONDON).dt.tz_localize(None)
    f["created"] = created_local.dt.normalize()
    f["target"] = pd.to_datetime(f["Forecast_Target_Date"], format="mixed", dayfirst=True).dt.normalize()
    for col in EFA:
        f[col] = pd.to_numeric(f[col], errors="coerce")
    ok = f[(f.target == d) & (f.created <= d - pd.Timedelta(days=1))].dropna(subset=EFA)
    latest = ok.sort_values("created").drop_duplicates("Service_Type", keep="last")
    vals = {}
    for _, r in latest.iterrows():
        key = str(r["Service_Type"]).replace("-", "").lower()
        vals[f"dc_{key}_efa_sum"] = float(r[EFA].sum()); vals[f"dc_{key}_efa_max"] = float(r[EFA].max())
    missing = set(FEATURES) - set(vals)
    if missing:
        raise ValueError(f"No complete admissible DC forecast: missing {sorted(missing)}")
    rule_avail = C.london_d0_utc(latest.created.max() + pd.Timedelta(days=1)) - pd.Timedelta(seconds=1)
    rows = latest.drop(columns=["created", "target"]).astype(str).to_dict("records")
    return {k: vals[k] for k in FEATURES}, rule_avail, rows


def capture(day, raw: bytes, captured_at, out_root=None) -> Path:
    vals, rule_avail, rows = select(raw, day)
    return C.write_manifest(day, SOURCE, raw, vals, captured_at, captured_at,
                            {"availability_basis": "observed_at_capture; created <= D-1 London",
                             "rule_available_at_utc": rule_avail.isoformat(), "selected_records": rows,
                             "endpoint": f"{API}?resource_id={RESOURCE}"}, out_root)


def main(day):
    C.guard_live_window(day); raw = fetch(); now = pd.Timestamp.now(tz="UTC")
    print(capture(day, raw, now))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--delivery-date", required=True); main(p.parse_args().delivery_date)
