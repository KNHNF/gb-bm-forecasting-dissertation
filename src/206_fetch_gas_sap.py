"""Fetch GB gas System Average Price (SAP) with first-published values and an ONS backup for history.

Primary: National Gas Data Portal item PUBOB603 "SAP, Actual Day" (p/kWh), downloaded with
latestFlag=N so every published vintage is kept:
https://data.nationalgas.com/api/find-gas-data-download?ids=PUBOB603&latestFlag=N&dateType=GASDAY&type=CSV&...
The first-published value for each gas day G is the row with the earliest `Applicable At`
(UK local time). That timestamp is the availability time (typically ~12:40 on G+1). The portal
only keeps a rolling window of vintages, so for older gas days the earliest *retained* vintage
is later than the true first publication, which is conservative.
Backup (history before the National Gas coverage starts, roughly pre-2022): ONS "System Average
Price (SAP) of gas", 2021 edition published 23 Dec 2021:
https://www.ons.gov.uk/economy/economicoutputandproductivity/output/datasets/systemaveragepricesapofgas/2021
ONS rows have no per-day publication time, so a cautious lag applies: gas day G is usable only
for targets D >= G + ONS_LAG_DAYS (7, matching the weekly ONS release cadence).
The ONS xlsx is parsed with the standard library (zipfile + XML), so no extra package is needed.
"""

import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
EXTERNAL = ROOT / "data" / "external"
API = "https://api.neso.energy/api/3/action/datastore_search"
LONDON = "Europe/London"
CUTOFF_RULE = "headline_london_D0"
UA = {"User-Agent": "Mozilla/5.0 (gb-bm-forecasting research)"}


def http_get(url: str, timeout: int = 180) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_resource(resource_id: str, page_size: int = 32_000) -> pd.DataFrame:
    """Page through one NESO CKAN datastore resource."""
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode({"resource_id": resource_id, "limit": page_size, "offset": offset})
        batch = json.loads(http_get(f"{API}?{query}"))["result"]["records"]
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
        time.sleep(0.2)
    frame = pd.DataFrame(rows)
    frame["source_resource_id"] = resource_id
    return frame.drop(columns=["_id"], errors="ignore")


def delivery_cutoff_utc(dates) -> pd.Series:
    """00:00 Europe/London at the start of each delivery date, in UTC (DST-aware)."""
    values = pd.to_datetime(pd.Series(dates), errors="raise")
    if getattr(values.dt, "tz", None) is not None:
        values = values.dt.tz_convert(LONDON).dt.tz_localize(None)
    return values.dt.normalize().dt.tz_localize(LONDON).dt.tz_convert("UTC")


def end_of_london_day_utc(dates) -> pd.Series:
    """Last second of each London calendar date (data dated X usable for targets >= X+1)."""
    values = pd.to_datetime(pd.Series(dates)).dt.normalize()
    return delivery_cutoff_utc(values + pd.Timedelta(days=1)).set_axis(values.index) - pd.Timedelta(seconds=1)


def write_outputs(name: str, features: pd.DataFrame, raw: pd.DataFrame, urls: list[str], rule_note: str, extra: dict | None = None) -> dict:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    out = EXTERNAL / f"{name}.parquet"
    raw_out = EXTERNAL / f"{name}_raw.parquet"
    raw = raw.copy()
    for col in raw.columns[raw.dtypes == object]:
        raw[col] = raw[col].astype("string")
    raw.to_parquet(raw_out, index=False)
    features.to_parquet(out, index=False)
    meta = {
        "source_urls": urls,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_rows": int(len(raw)),
        "feature_rows": int(len(features)),
        "delivery_date_min": str(features["delivery_date"].min().date()) if len(features) else None,
        "delivery_date_max": str(features["delivery_date"].max().date()) if len(features) else None,
        "cutoff_rule": CUTOFF_RULE,
        "asof_rule": rule_note,
        "raw_sha256": hashlib.sha256(raw_out.read_bytes()).hexdigest(),
        "features_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "script": Path(__file__).name,
        **(extra or {}),
    }
    (EXTERNAL / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def assert_asof(features: pd.DataFrame) -> None:
    """Every used record must be available strictly before the delivery cut-off."""
    used = features.dropna(subset=["source_available_at_utc"])
    if not (used["source_available_at_utc"] < used["cutoff_utc"]).all():
        bad = int((used["source_available_at_utc"] >= used["cutoff_utc"]).sum())
        raise ValueError(f"{bad} feature rows use data available at or after the cut-off")
    if "cutoff_rule" not in features or not (features["cutoff_rule"] == CUTOFF_RULE).all():
        raise ValueError("cutoff_rule label missing")


def latest_admissible(rows: pd.DataFrame, targets, key: str, cols: list[str]) -> pd.DataFrame:
    """For each target date pick the row with the largest `key` whose available_from_utc < cutoff."""
    targets = pd.DatetimeIndex(pd.to_datetime(pd.Series(targets)).dt.normalize().unique()).sort_values()
    cutoffs = delivery_cutoff_utc(targets)
    rows = rows.sort_values([key, "available_from_utc"]).reset_index(drop=True)
    out = []
    for target, cutoff in zip(targets, cutoffs):
        ok = rows.loc[rows["available_from_utc"] < cutoff]
        if ok.empty:
            continue
        best = ok.iloc[-1]
        rec = {"delivery_date": target, "cutoff_utc": cutoff, "source_key": best[key],
               "source_available_at_utc": best["available_from_utc"]}
        rec.update({c: best[c] for c in cols})
        out.append(rec)
    frame = pd.DataFrame(out)
    frame["cutoff_rule"] = CUTOFF_RULE
    return frame

import re
import zipfile
import xml.etree.ElementTree as ET

NAME = "gas_sap"
NG_URL = "https://data.nationalgas.com/api/find-gas-data-download"
ONS_URL = ("https://www.ons.gov.uk/file?uri=/economy/economicoutputandproductivity/output/datasets/"
           "systemaveragepricesapofgas/2021/systemaveragepriceofgasdataset231221.xlsx")
NG_START = "2021-06-01"
ONS_LAG_DAYS = 7


def fetch_national_gas(start: str = NG_START, end: str | None = None) -> pd.DataFrame:
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.now().normalize()
    frames = []
    for month in pd.period_range(pd.Timestamp(start), end_ts, freq="M"):
        query = urllib.parse.urlencode({"applicableFor": "Y", "dateFrom": f"{month.start_time:%Y-%m-%d}T00:00:00",
                                        "dateTo": f"{month.end_time:%Y-%m-%d}T23:59:59", "dateType": "GASDAY",
                                        "latestFlag": "N", "ids": "PUBOB603", "type": "CSV"})
        body = http_get(f"{NG_URL}?{query}").decode("utf-8-sig")
        if body.count("\n") > 1:
            frames.append(pd.read_csv(io.StringIO(body)))
        time.sleep(0.3)
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def read_xlsx_sheet(blob: bytes, sheet_name: str) -> list[list]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    zf = zipfile.ZipFile(io.BytesIO(blob))
    shared = []
    if "xl/sharedStrings.xml" in zf.namelist():
        for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    rid = next(s.get(f"{{{ns['r']}}}id") for s in wb.find("m:sheets", ns) if s.get("name") == sheet_name)
    path = "xl/" + target[rid].lstrip("/").removeprefix("xl/")
    rows = []
    for row in ET.fromstring(zf.read(path)).iter(f"{{{ns['m']}}}row"):
        vals = {}
        for c in row.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            v = c.find("m:v", ns)
            text = v.text if v is not None else None
            if c.get("t") == "s" and text is not None:
                text = shared[int(text)]
            elif c.get("t") == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            vals[col] = text
        rows.append([vals.get("A"), vals.get("B")])
    return rows


def parse_ons(rows: list[list]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["applicable_for", "value"])
    serial = pd.to_numeric(frame["applicable_for"], errors="coerce")
    dates = pd.to_datetime(serial, unit="D", origin="1899-12-30").fillna(pd.to_datetime(frame["applicable_for"], errors="coerce", dayfirst=True))
    out = pd.DataFrame({"gas_day": dates.dt.normalize(), "sap_p_kwh": pd.to_numeric(frame["value"], errors="coerce")}).dropna()
    return out.drop_duplicates("gas_day", keep="last")


def first_published_ng(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["gas_day"] = pd.to_datetime(frame["Applicable For"], format="%d/%m/%Y")
    local = pd.to_datetime(frame["Applicable At"], format="%d/%m/%Y %H:%M:%S")
    frame["available_from_utc"] = local.dt.tz_localize(LONDON, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    frame["available_from_utc"] = frame["available_from_utc"].fillna(  # ambiguous autumn hour: take the later reading
        local.dt.tz_localize(LONDON, ambiguous=np.zeros(len(local), dtype=bool), nonexistent="shift_forward").dt.tz_convert("UTC"))
    frame["sap_p_kwh"] = pd.to_numeric(frame["Value"], errors="coerce")
    first = frame.dropna(subset=["sap_p_kwh"]).sort_values("available_from_utc").drop_duplicates("gas_day", keep="first")
    return first.assign(sap_source="national_gas_first_published")[["gas_day", "sap_p_kwh", "available_from_utc", "sap_source"]]


def combine(ng: pd.DataFrame, ons: pd.DataFrame) -> pd.DataFrame:
    start = ng["gas_day"].min() if len(ng) else pd.Timestamp.max
    backup = ons.loc[ons["gas_day"] < start].copy()
    backup["available_from_utc"] = end_of_london_day_utc(backup["gas_day"] + pd.Timedelta(days=ONS_LAG_DAYS - 1)).set_axis(backup.index)
    backup["sap_source"] = f"ons_2021_edition_lag{ONS_LAG_DAYS}d"
    return pd.concat([backup, ng], ignore_index=True).sort_values("gas_day").reset_index(drop=True)


def asof_features(series: pd.DataFrame, targets=None) -> pd.DataFrame:
    if targets is None:
        targets = pd.date_range(series["gas_day"].min() + pd.Timedelta(days=2), series["gas_day"].max() + pd.Timedelta(days=2))
    targets = pd.DatetimeIndex(pd.to_datetime(pd.Series(targets)).dt.normalize())
    cut = delivery_cutoff_utc(targets).set_axis(targets)
    out = []
    for target in targets:
        ok = series.loc[series["available_from_utc"] < cut[target]]
        if ok.empty:
            continue
        last = ok.iloc[-1]
        window = ok.loc[ok["gas_day"] > last["gas_day"] - pd.Timedelta(days=7)]
        out.append({"delivery_date": target, "cutoff_utc": cut[target], "source_available_at_utc": ok["available_from_utc"].max(),
                    "sap_latest_p_kwh": last["sap_p_kwh"], "sap_latest_gas_day": last["gas_day"],
                    "sap_lag_days": (target - last["gas_day"]).days, "sap_7d_mean_p_kwh": window["sap_p_kwh"].mean(),
                    "sap_source": last["sap_source"]})
    feats = pd.DataFrame(out)
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats


def main() -> None:
    ng_raw = fetch_national_gas()
    ons_blob = http_get(ONS_URL)
    ons = parse_ons(read_xlsx_sheet(ons_blob, "System Average Price"))
    series = combine(first_published_ng(ng_raw), ons)
    features = asof_features(series)
    assert_asof(features)
    raw = pd.concat([ng_raw.assign(source_table="national_gas_PUBOB603"),
                     ons.assign(source_table="ons_2021_edition").astype({"gas_day": "string"})], ignore_index=True)
    meta = write_outputs(NAME, features, raw, [f"{NG_URL}?ids=PUBOB603&latestFlag=N&dateType=GASDAY&type=CSV (monthly windows from {NG_START})", ONS_URL],
                         f"National Gas: first-published Applicable At (UK local) < cut-off; ONS backup: gas day G usable for D >= G+{ONS_LAG_DAYS}",
                         {"national_gas_first_gas_day": str(series.loc[series["sap_source"].str.startswith("national"), "gas_day"].min().date()),
                          "ons_rows_used": int((~series["sap_source"].str.startswith("national")).sum())})
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
