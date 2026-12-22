"""
Fetch FOU2T14D generation availability from the BMRS *publish-time* archive.

Do NOT use GET /forecast/availability/daily for history. That route ignores
from/to and always returns the current ~14-day window (see
generation-availability-FINDINGS.md in the parent Uni Projects folder).

Correct endpoint:
  GET /datasets/FOU2T14D
    ?publishDateTimeFrom=YYYY-MM-DDT00:00Z
    &publishDateTimeTo=YYYY-MM-DDT23:59Z
    &format=json

BMRS archive for this dataset is empty before ~2021-04-01. Pulls earlier than
that return zero rows and are skipped.

Outputs under data/raw/generation_availability/:
  chunks/pub_YYYY-MM-DD.parquet   raw rows for that publish calendar day
                                  (this IS the raw archive; no giant concat)
  fou2t14d_day_ahead_wide.parquet one row per forecastDate, fuel columns,
                                  latest publish with publishTime before
                                  forecastDate (ex-ante / no look-ahead)

Also moves the misleading live-snapshot CSV
  2019-01-01_to_2026-06-29.csv
into _archive/ if present.

Resume-safe: existing non-empty chunk files are skipped.
Day-ahead build streams chunks in batches so the laptop does not OOM.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

# ---- CONFIG -------------------------------------------------------

START = date(2021, 4, 1)   # archive start; earlier days are empty
END = date(2026, 8, 12)    # through today (inclusive)

BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/FOU2T14D"
OUT_DIR = Path(__file__).parent.parent / "data" / "raw" / "generation_availability"
CHUNK_DIR = OUT_DIR / "chunks"
ARCHIVE_DIR = OUT_DIR / "_archive"

SLEEP_SECONDS = 0.35
TIMEOUT = 120
RETRIES = 3

# Misleading live-only snapshot from the wrong endpoint
BAD_CSV_NAME = "2019-01-01_to_2026-06-29.csv"

# ---- FETCH --------------------------------------------------------


def fetch_publish_day(d: date) -> list[dict]:
    params = {
        "publishDateTimeFrom": f"{d.isoformat()}T00:00:00Z",
        "publishDateTimeTo": f"{d.isoformat()}T23:59:59Z",
        "format": "json",
    }
    last_err: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            resp = requests.get(BASE_URL, params=params, timeout=TIMEOUT)
            resp.raise_for_status()
            return resp.json().get("data", [])
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Failed {d} after {RETRIES} tries: {last_err}")


def archive_bad_csv() -> None:
    bad = OUT_DIR / BAD_CSV_NAME
    if not bad.exists():
        return
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    dest = ARCHIVE_DIR / f"{BAD_CSV_NAME}.live_snapshot_only"
    if dest.exists():
        bad.unlink()
        print(f"Removed duplicate bad CSV (archive already has {dest.name})")
        return
    bad.rename(dest)
    print(f"Archived misleading CSV -> {dest}")


def _admissible_latest(df: pd.DataFrame) -> pd.DataFrame:
    """Ex-ante filter + latest publish per (forecastDate, fuelType)."""
    if df.empty:
        return df
    out = df.copy()
    out["publishTime"] = pd.to_datetime(out["publishTime"], utc=True)
    out["forecastDate"] = pd.to_datetime(out["forecastDate"]).dt.normalize()
    cutoff = out["forecastDate"].dt.tz_localize("UTC")
    out = out.loc[out["publishTime"] < cutoff, ["forecastDate", "fuelType", "outputUsable", "publishTime"]]
    if out.empty:
        return out
    return (
        out.sort_values("publishTime")
        .drop_duplicates(subset=["forecastDate", "fuelType"], keep="last")
    )


def build_day_ahead_from_chunks(chunk_dir: Path, flush_every: int = 60) -> pd.DataFrame:
    """Stream chunks; keep only best publish so far. Avoids a multi-GB concat."""
    acc: list[pd.DataFrame] = []
    seen = 0
    for path in sorted(chunk_dir.glob("pub_*.parquet")):
        part = pd.read_parquet(path)
        if part.empty:
            continue
        latest = _admissible_latest(part)
        if latest.empty:
            continue
        acc.append(latest)
        seen += 1
        if len(acc) >= flush_every:
            merged = pd.concat(acc, ignore_index=True)
            acc = [
                merged.sort_values("publishTime").drop_duplicates(
                    subset=["forecastDate", "fuelType"], keep="last"
                )
            ]
            print(f"  day-ahead merge flush after {seen} non-empty chunks", flush=True)

    if not acc:
        raise RuntimeError("No admissible ex-ante rows in any chunk")

    latest = (
        pd.concat(acc, ignore_index=True)
        .sort_values("publishTime")
        .drop_duplicates(subset=["forecastDate", "fuelType"], keep="last")
    )

    wide = latest.pivot_table(
        index="forecastDate",
        columns="fuelType",
        values="outputUsable",
        aggfunc="last",
    )
    wide = wide.add_prefix("avail_")
    wide["avail_sum"] = wide.sum(axis=1, min_count=1)
    pub_meta = (
        latest.groupby("forecastDate")["publishTime"].max().rename("publishTime_used")
    )
    wide = wide.join(pub_meta)
    wide = wide.reset_index().rename(columns={"forecastDate": "settlementDate"})
    wide["settlementDate"] = wide["settlementDate"].dt.date.astype(str)
    return wide.sort_values("settlementDate").reset_index(drop=True)


def build_day_ahead_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Single-frame helper (tests / small pulls). Prefer build_day_ahead_from_chunks."""
    latest = _admissible_latest(df)
    if latest.empty:
        raise RuntimeError("No admissible ex-ante rows after publishTime < forecastDate filter")
    wide = latest.pivot_table(
        index="forecastDate",
        columns="fuelType",
        values="outputUsable",
        aggfunc="last",
    )
    wide = wide.add_prefix("avail_")
    wide["avail_sum"] = wide.sum(axis=1, min_count=1)
    pub_meta = (
        latest.groupby("forecastDate")["publishTime"].max().rename("publishTime_used")
    )
    wide = wide.join(pub_meta)
    wide = wide.reset_index().rename(columns={"forecastDate": "settlementDate"})
    wide["settlementDate"] = wide["settlementDate"].dt.date.astype(str)
    return wide.sort_values("settlementDate").reset_index(drop=True)


def run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    archive_bad_csv()

    current = START
    fetched = 0
    skipped = 0
    empty = 0
    errors = 0

    while current <= END:
        chunk_path = CHUNK_DIR / f"pub_{current.isoformat()}.parquet"
        if chunk_path.exists() and chunk_path.stat().st_size > 0:
            print(f"{current} skip (exists)", flush=True)
            skipped += 1
            current += timedelta(days=1)
            continue

        print(f"{current} fetch ...", end=" ", flush=True)
        try:
            rows = fetch_publish_day(current)
            if not rows:
                print("0 rows (empty archive day)")
                empty += 1
                # Write empty marker so we do not re-hit forever
                pd.DataFrame().to_parquet(chunk_path, index=False)
            else:
                df = pd.DataFrame(rows)
                df.to_parquet(chunk_path, index=False)
                print(f"{len(df)} rows")
                fetched += 1
        except Exception as e:
            print(f"ERROR: {e}")
            errors += 1

        time.sleep(SLEEP_SECONDS)
        current += timedelta(days=1)

    print(
        f"\nFetch pass done. fetched={fetched} skipped={skipped} "
        f"empty={empty} errors={errors}"
    )
    if errors:
        print("Re-run the script to retry failed days (resume-safe).")
        return

    n_chunks = len(list(CHUNK_DIR.glob("pub_*.parquet")))
    if n_chunks == 0:
        print("No chunks on disk. Nothing to write.")
        return

    print(f"\nBuilding day-ahead wide from {n_chunks} chunk files (streaming)...")
    wide = build_day_ahead_from_chunks(CHUNK_DIR)
    wide_path = OUT_DIR / "fou2t14d_day_ahead_wide.parquet"
    wide.to_parquet(wide_path, index=False)
    print(f"Wrote {len(wide):,} day-ahead rows -> {wide_path}")
    print(f"Date range: {wide['settlementDate'].iloc[0]} to {wide['settlementDate'].iloc[-1]}")
    print(f"Columns: {list(wide.columns)}")
    print("\n--- Sanity (head) ---")
    print(wide.head(3).to_string(index=False))
    print("Raw archive = chunks/ (no single fou2t14d_raw.parquet; too large for this machine).")


if __name__ == "__main__":
    t0 = datetime.now(timezone.utc)
    run()
    elapsed = (datetime.now(timezone.utc) - t0).total_seconds()
    print(f"\nElapsed {elapsed / 60:.1f} min")
