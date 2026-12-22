"""Live adapter: National Gas SAP (PUBOB603, Actual Day, p/kWh), FIRST-PUBLISHED value only.

Download uses latestFlag=N so every published vintage is visible. For each gas day the
first-published row is the one with the earliest `Applicable At` (UK local wall clock; the
ambiguous autumn hour takes the later instant). A gas day is admissible for delivery day D only if
that first publication is strictly before London D0; later revisions are never used, even when
they are also before the cut-off. sap_latest_p_kwh = first-published value of the latest admissible
gas day (matches src/206 national_gas_first_published). Availability = that first publication.
"""
import argparse, importlib.util, io, urllib.parse
from pathlib import Path
import pandas as pd

_s = importlib.util.spec_from_file_location("lmc", Path(__file__).parent / "254_live_manifest_common.py")
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
SOURCE = "gas_sap"
NG_URL = "https://data.nationalgas.com/api/find-gas-data-download"


def fetch(day) -> bytes:
    d = pd.Timestamp(day).normalize()
    q = urllib.parse.urlencode({"applicableFor": "Y", "dateFrom": f"{d - pd.Timedelta(days=10):%Y-%m-%d}T00:00:00",
                                "dateTo": f"{d:%Y-%m-%d}T23:59:59", "dateType": "GASDAY", "latestFlag": "N",
                                "ids": "PUBOB603", "type": "CSV"})
    return C.http_get(f"{NG_URL}?{q}")


def select(raw: bytes, day):
    d = pd.Timestamp(day).normalize(); cutoff = C.london_d0_utc(d)
    f = pd.read_csv(io.StringIO(raw.decode("utf-8-sig")))
    f["gas_day"] = pd.to_datetime(f["Applicable For"], format="%d/%m/%Y")
    f["published_utc"] = C.localize_london_late(pd.to_datetime(f["Applicable At"], format="%d/%m/%Y %H:%M:%S"))
    f["value"] = pd.to_numeric(f["Value"], errors="coerce")
    f = f.dropna(subset=["value"])
    first = f.sort_values("published_utc", kind="stable").drop_duplicates("gas_day", keep="first")
    ok = first[(first.published_utc < cutoff) & (first.gas_day < d)]
    if ok.empty:
        raise ValueError("No first-published SAP available before London D0")
    best = ok.sort_values("gas_day").iloc[-1]
    ev = {"sap_gas_day": str(best.gas_day.date()), "sap_lag_days": int((d - best.gas_day).days),
          "first_published_applicable_at_local": str(best["Applicable At"]),
          "excluded_late_first_publications": first[first.published_utc >= cutoff].gas_day.dt.date.astype(str).tolist()}
    return {"sap_latest_p_kwh": float(best.value)}, best.published_utc, ev


def capture(day, raw: bytes, captured_at, out_root=None) -> Path:
    vals, avail, ev = select(raw, day)
    ev.update({"availability_basis": "first-published Applicable At (Europe/London)", "endpoint": f"{NG_URL}?ids=PUBOB603&latestFlag=N"})
    return C.write_manifest(day, SOURCE, raw, vals, avail, captured_at, ev, out_root)


def main(day):
    C.guard_live_window(day); raw = fetch(day); print(capture(day, raw, pd.Timestamp.now(tz="UTC")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--delivery-date", required=True); main(p.parse_args().delivery_date)
