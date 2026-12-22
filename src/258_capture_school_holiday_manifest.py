"""Deterministic school-holiday feature -> manifest fragment.

school_holiday_share(D) = sum over local authorities of Multiplier x School_Holiday on date D,
from the NESO school-holiday-percentages resource for D's school year (same formula and
duplicate rule as src/200). The value is a pure function of the hashed calendar payload; the
calendar is published in advance, and the availability evidence is the time that payload was
obtained (fetch time, or --available-at for a previously saved copy), which must be before D0.
"""
import argparse, importlib.util, json, urllib.parse
from pathlib import Path
import pandas as pd

_s = importlib.util.spec_from_file_location("lmc", Path(__file__).parent / "254_live_manifest_common.py")
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
SOURCE = "school_holidays"
API = "https://api.neso.energy/api/3/action/datastore_search"
RESOURCES = {"2025/26": "73c68bc9-d08b-4173-bfef-6ba1ac0684a9", "2026/27": "5e4bb837-a43b-4709-91e6-ddf8ca9a660a"}


def school_year(day) -> str:
    d = pd.Timestamp(day); y = d.year if d.month >= 9 else d.year - 1
    return f"{y}/{str(y + 1)[2:]}"


def fetch(day) -> bytes:
    label = school_year(day)
    if label not in RESOURCES:
        raise ValueError(f"No NESO school-holiday resource configured for {label}")
    q = urllib.parse.urlencode({"resource_id": RESOURCES[label], "limit": 32000})
    return C.http_get(f"{API}?{q}")


def share(raw: bytes, day):
    d = pd.Timestamp(day).normalize()
    f = pd.DataFrame(json.loads(raw)["result"]["records"])
    f["date"] = pd.to_datetime(f["Date"]).dt.normalize()
    f = f[f.date == d]
    if f.empty:
        raise ValueError("Delivery date not in school-holiday calendar")
    f = f.drop_duplicates(["Local_Authority", "date"], keep="last")
    w = pd.to_numeric(f["Multiplier"], errors="coerce") * pd.to_numeric(f["School_Holiday"], errors="coerce")
    if w.isna().any():
        raise ValueError("Non-numeric school-holiday row")
    return round(float(w.sum()), 12), int(f.Local_Authority.nunique())


def capture(day, raw: bytes, available_at, captured_at, out_root=None) -> Path:
    v, n = share(raw, day)
    return C.write_manifest(day, SOURCE, raw, {"school_holiday_share": v}, available_at, captured_at,
                            {"availability_basis": "calendar known in advance; payload obtained at source_available_at_utc",
                             "authorities": n, "school_year": school_year(day)}, out_root)


def main(day, payload=None, available_at=None):
    C.guard_live_window(day); now = pd.Timestamp.now(tz="UTC")
    raw = Path(payload).read_bytes() if payload else fetch(day)
    print(capture(day, raw, available_at or now, now))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--delivery-date", required=True)
    p.add_argument("--payload"); p.add_argument("--available-at"); a = p.parse_args(); main(a.delivery_date, a.payload, a.available_at)
