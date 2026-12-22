"""Fetch Elexon's REMIT outage notification archive in full, item I94 on
the vault's candidate list. The API enforces a 1-day maximum query
window per call (confirmed 2026-09-17 from its own 400 error message),
so this makes one call per calendar day across the dissertation's full
sample range, roughly 2,600 calls.

Confirmed genuinely historical 2026-09-17 (a 2020-01-01 query returned
records with publishTime actually dated 2020-01-01, not live data,
the exact check this dissertation's own BMRS gotcha requires before
trusting any new v2 endpoint).

Saves incrementally (append to a JSONL file every day, not held in
memory until the end) so a crash or rate-limit failure partway through
loses at most the in-flight day, not the whole run. Retries on 429 with
exponential backoff, per the endpoint's own documented error code.

Outputs:
  data/raw/remit_outages/remit_outages_2019-2026.jsonl (raw, immutable once complete)
  results/110_remit_fetch_progress.csv (per-day record counts, for resuming/auditing)
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "remit_outages"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

API = "https://data.elexon.co.uk/bmrs/api/v1/datasets/REMIT"
START_DATE = date(2019, 1, 1)
END_DATE = date(2026, 6, 29)  # matches this dissertation's own sample end
OUT_PATH = RAW_DIR / "remit_outages_2019-2026.jsonl"
PROGRESS_PATH = RESULTS / "110_remit_fetch_progress.csv"
SLEEP_BETWEEN_CALLS = 0.3
MAX_RETRIES = 5


def fetch_day(day: date) -> list[dict]:
    params = {
        "publishDateTimeFrom": f"{day.isoformat()}T00:00:00Z",
        "publishDateTimeTo": f"{day.isoformat()}T23:59:59Z",
        "format": "json",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as fh:
                d = json.load(fh)
            return d.get("data", [])
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < MAX_RETRIES:
                backoff = 2 ** attempt
                print(f"    429 rate-limited on {day}, retry {attempt}/{MAX_RETRIES} after {backoff}s")
                time.sleep(backoff)
                continue
            raise
        except urllib.error.URLError as e:
            if attempt < MAX_RETRIES:
                backoff = 2 ** attempt
                print(f"    network error on {day} ({e}), retry {attempt}/{MAX_RETRIES} after {backoff}s")
                time.sleep(backoff)
                continue
            raise
    return []


def already_fetched_days() -> set:
    if not PROGRESS_PATH.exists():
        return set()
    prog = pd.read_csv(PROGRESS_PATH)
    return set(pd.to_datetime(prog["date"]).dt.date)


def run():
    done_days = already_fetched_days()
    if done_days:
        print(f"Resuming: {len(done_days)} days already fetched per {PROGRESS_PATH.name}")

    all_days = [START_DATE + timedelta(days=i) for i in range((END_DATE - START_DATE).days + 1)]
    remaining = [d for d in all_days if d not in done_days]
    print(f"Fetching {len(remaining)} of {len(all_days)} days, {START_DATE} to {END_DATE}")

    progress_rows = []
    if PROGRESS_PATH.exists():
        progress_rows = pd.read_csv(PROGRESS_PATH).to_dict("records")

    t0 = time.time()
    with open(OUT_PATH, "a", encoding="utf-8") as out_fh:
        for i, day in enumerate(remaining, start=1):
            records = fetch_day(day)
            for rec in records:
                out_fh.write(json.dumps(rec) + "\n")
            out_fh.flush()
            progress_rows.append({"date": day.isoformat(), "n_records": len(records)})

            if i % 50 == 0 or i == len(remaining):
                pd.DataFrame(progress_rows).to_csv(PROGRESS_PATH, index=False)
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(remaining)} days, {day} ({len(records)} records), "
                      f"~{rate * (len(remaining) - i) / 60:.0f} min left", flush=True)

            time.sleep(SLEEP_BETWEEN_CALLS)

    pd.DataFrame(progress_rows).to_csv(PROGRESS_PATH, index=False)
    total_records = sum(r["n_records"] for r in progress_rows)
    print(f"\nDone. {total_records:,} total records across {len(progress_rows)} days.")
    print(f"Saved {OUT_PATH}")
    print(f"Saved {PROGRESS_PATH}")


if __name__ == "__main__":
    run()
