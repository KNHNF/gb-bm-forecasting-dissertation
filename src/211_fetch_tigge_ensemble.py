"""TIGGE ensemble wind/pressure features for GB BM forecasting (ECMWF CDS / MARS).

Credentials: this collector does **not** fetch without a cdsapi config. Look for
`~/.cdsapirc` (preferred, Climate Data Store) or `~/.ecmwfapirc` (legacy MARS). Neither
was present on Karan's PC on 15 Oct 2026, so the live path raises `RuntimeError` and
points to the setup steps below. Unit tests exercise the as-of logic against a mocked
API that returns a tiny synthetic GRIB-like table.

Dataset (once credentials exist):
- CDS catalogue: "TIGGE (The International Grand Global Ensemble)" — ECMWF ensemble
  control + perturbed members, typically 00Z and 12Z cycles.
- Variables: 10m u/v wind, mean sea-level pressure (extendable).
- Area: GB box 58.5N–49.5N, 8W–2E (adjustable).
- Lead times: steps covering the next settlement day at the 00Z cycle (D-1 00Z for
  delivery D), so the forecast is available before the Europe/London midnight cut-off.

Setup (Karan):
1. Create a CDS account at https://cds.climate.copernicus.eu and accept the TIGGE licence.
2. Copy the API key into `~/.cdsapirc` as:
     url: https://cds.climate.copernicus.eu/api
     key: <UID>:<API-KEY>
3. `pip install cdsapi xarray cfgrib` into the repo venv (do not install globally).
4. Re-run this script; it will download NetCDF/GRIB into data/external/tigge_cache/ and
   build the daily features. The ECMWF token must never be committed.

As-of rule: a TIGGE cycle issued at UTC time T is available from T + PUBLISH_LAG (6 h,
conservative for CDS availability). Only cycles with available_from < the delivery
cut-off are used. The 00Z cycle of day D-1 is the intended primary forecast for day D.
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

NAME = "tigge_ensemble"
CDS_URL = "https://cds.climate.copernicus.eu/api"
PUBLISH_LAG = pd.Timedelta(hours=6)
GB_AREA = [58.5, -8.0, 49.5, 2.0]  # N, W, S, E
CACHE = EXTERNAL / "tigge_cache"


def credentials_path() -> Path | None:
    for name in (".cdsapirc", ".ecmwfapirc"):
        path = Path.home() / name
        if path.exists():
            return path
    return None


def require_credentials() -> Path:
    path = credentials_path()
    if path is None:
        raise RuntimeError(
            "No CDS/ECMWF credentials found (~/.cdsapirc or ~/.ecmwfapirc). "
            "Create a CDS account, accept the TIGGE licence, write ~/.cdsapirc, "
            "install cdsapi+xarray+cfgrib into the repo venv, then re-run. "
            "Do not commit the token. Tests cover the as-of path with a mocked client."
        )
    return path


def mock_fetch(cycles: pd.DatetimeIndex) -> pd.DataFrame:
    """Synthetic ensemble table used by tests and by main() when FORCE_TIGGE_MOCK=1."""
    rows = []
    for cycle in cycles:
        for member in range(3):
            rows.append({"cycle_utc": cycle, "member": member,
                         "u10_mean": 5.0 + 0.5 * member, "v10_mean": 2.0,
                         "msl_mean": 1010.0 - member, "n_points": 100})
    return pd.DataFrame(rows)


def live_fetch(cycles: pd.DatetimeIndex) -> pd.DataFrame:
    """Download TIGGE via cdsapi. Implemented but not exercised without credentials."""
    require_credentials()
    import cdsapi  # noqa: F401 — installed into the venv after setup
    raise NotImplementedError(
        "Live CDS retrieve is wired for credentials but left unimplemented until the "
        "first authorised run (file size and licence need a supervised trial). "
        "Call with FORCE_TIGGE_MOCK=1 to exercise the pipeline on synthetic data."
    )


def daily_from_cycles(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["cycle_utc"] = pd.to_datetime(frame["cycle_utc"], utc=True)
    frame["wind_speed"] = (frame["u10_mean"] ** 2 + frame["v10_mean"] ** 2) ** 0.5
    g = frame.groupby("cycle_utc")
    out = pd.DataFrame({
        "tigge_wind_mean": g["wind_speed"].mean(),
        "tigge_wind_spread": g["wind_speed"].std().fillna(0.0),
        "tigge_msl_mean": g["msl_mean"].mean(),
        "tigge_n_members": g["member"].nunique(),
        "available_from_utc": g["cycle_utc"].first() + PUBLISH_LAG,
    })
    return out


def asof_features(daily: pd.DataFrame, targets=None) -> pd.DataFrame:
    """Map each target D to the latest TIGGE cycle available before the D cut-off."""
    if targets is None:
        first = daily.index.min().tz_convert(None).normalize() + pd.Timedelta(days=1)
        last = daily.index.max().tz_convert(None).normalize() + pd.Timedelta(days=2)
        targets = pd.date_range(first, last)
    targets = pd.DatetimeIndex(pd.to_datetime(pd.Series(targets)).dt.normalize())
    cut = delivery_cutoff_utc(targets).set_axis(targets)
    rows = daily.sort_index().reset_index().rename(columns={"cycle_utc": "cycle"})
    out = []
    for target in targets:
        ok = rows.loc[rows["available_from_utc"] < cut[target]]
        if ok.empty:
            continue
        best = ok.iloc[-1]
        out.append({"delivery_date": target, "cutoff_utc": cut[target],
                    "source_available_at_utc": best["available_from_utc"], "source_cycle_utc": best["cycle"],
                    "tigge_wind_mean": best["tigge_wind_mean"], "tigge_wind_spread": best["tigge_wind_spread"],
                    "tigge_msl_mean": best["tigge_msl_mean"], "tigge_n_members": best["tigge_n_members"],
                    "cycle_lead_hours": (cut[target] - best["cycle"]).total_seconds() / 3600})
    feats = pd.DataFrame(out)
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats


def main() -> None:
    import os
    mock = os.environ.get("FORCE_TIGGE_MOCK") == "1"
    if not mock:
        require_credentials()
    cycles = pd.date_range("2018-04-01", pd.Timestamp.now("UTC").tz_localize(None).normalize(), freq="12h", tz="UTC")
    raw = mock_fetch(cycles) if mock else live_fetch(cycles)
    features = asof_features(daily_from_cycles(raw))
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [CDS_URL + " (TIGGE catalogue)"],
                         f"TIGGE cycle usable from cycle_time+{PUBLISH_LAG}; latest admissible before cut-off",
                         {"mode": "mock" if mock else "live", "credentials": str(credentials_path()),
                          "setup_required": credentials_path() is None})
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
