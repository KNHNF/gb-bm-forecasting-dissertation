"""Poll the NESO daily balancing cost feed and log what is published when (publication lag and revisions).

Each run writes a new timestamped snapshot (never overwritten) and appends one line to polls_log.csv with the poll time,
latest settlement date, row count, SHA-256 and lag in days. Run once a day (or at least weekly). Comparing snapshots later
gives the real first-seen date of each settlement date and any revision. Read-only against the public NESO API.
"""
import hashlib, importlib.util
from datetime import datetime, UTC
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent; OUT = ROOT / "data" / "raw" / "neso_daily_balancing_costs" / "polls"

def load():
    s = importlib.util.spec_from_file_location("rec06", ROOT / "src" / "06_reconcile_target.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m.load_neso()

def main():
    OUT.mkdir(parents=True, exist_ok=True); now = datetime.now(UTC)
    df = load(); latest = pd.to_datetime(df["SETT_DATE"]).max()
    path = OUT / f"poll_{now:%Y%m%dT%H%M%SZ}.parquet"
    with open(path, "xb") as fh: df.to_parquet(fh, index=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    row = pd.DataFrame([{"poll_utc": now.isoformat(), "file": path.name, "rows": len(df), "latest_sett_date": str(latest.date()),
                         "lag_days": (pd.Timestamp(now).tz_localize(None).normalize() - latest).days, "sha256": sha}])
    log = OUT / "polls_log.csv"; row.to_csv(log, mode="a", header=not log.exists(), index=False); print(row.to_string(index=False))

if __name__ == "__main__":
    main()
