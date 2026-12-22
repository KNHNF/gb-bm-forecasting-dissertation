"""Fetch historic Premier League fixture times for an exploratory spike event study.

The source reports realised fixture times, not a dated schedule-vintage archive.
It may support descriptive and development-only work, but cannot become a
retained h=48 feature until schedule availability is independently verified.
"""

import argparse
import hashlib
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "premier_league_fixtures"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SEASONS = ("1920", "2021", "2122", "2223", "2324", "2425")
URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"


def parse_fixtures(frame: pd.DataFrame, season: str, source_url: str, retrieved_at_utc: str) -> pd.DataFrame:
    required = {"Date", "Time", "HomeTeam", "AwayTeam"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"fixture source missing columns: {sorted(missing)}")
    work = frame.loc[:, ["Date", "Time", "HomeTeam", "AwayTeam"]].copy()
    work = work.dropna(subset=["Date", "Time", "HomeTeam", "AwayTeam"])
    local_time = pd.to_datetime(
        work["Date"].astype(str).str.strip() + " " + work["Time"].astype(str).str.strip(),
        dayfirst=True,
        errors="coerce",
    )
    if local_time.isna().any():
        raise ValueError("fixture source contains an unparseable date or kick-off time")
    kickoff_utc = local_time.dt.tz_localize("Europe/London", ambiguous="raise", nonexistent="shift_forward").dt.tz_convert("UTC")
    output = pd.DataFrame({
        "fixture_date": kickoff_utc.dt.tz_localize(None).dt.normalize(),
        "kickoff_utc": kickoff_utc,
        "home_team": work["HomeTeam"].astype(str),
        "away_team": work["AwayTeam"].astype(str),
        "season": season,
        "source_url": source_url,
        "retrieved_at_utc": retrieved_at_utc,
        "schedule_vintage_verified": False,
        "admissibility": "exploratory_actual_fixture_time",
    })
    if output.duplicated(["kickoff_utc", "home_team", "away_team"]).any():
        raise ValueError("duplicate fixture keys")
    return output.sort_values("kickoff_utc").reset_index(drop=True)


def fetch_season(season: str) -> tuple[pd.DataFrame, dict]:
    source_url = URL_TEMPLATE.format(season=season)
    with urlopen(source_url, timeout=120) as response:
        payload = response.read()
    retrieved_at_utc = datetime.now(timezone.utc).isoformat()
    RAW.mkdir(parents=True, exist_ok=True)
    raw_path = RAW / f"premier_league_{season}.csv"
    raw_path.write_bytes(payload)
    frame = pd.read_csv(BytesIO(payload), encoding="latin1")
    fixtures = parse_fixtures(frame, season, source_url, retrieved_at_utc)
    return fixtures, {
        "season": season,
        "source_url": source_url,
        "retrieved_at_utc": retrieved_at_utc,
        "raw_sha256": hashlib.sha256(payload).hexdigest(),
        "raw_rows": len(frame),
        "fixture_rows": len(fixtures),
        "date_min": fixtures["fixture_date"].min().date().isoformat(),
        "date_max": fixtures["fixture_date"].max().date().isoformat(),
        "admissibility": "exploratory_actual_fixture_time",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="+", default=SEASONS)
    args = parser.parse_args()
    frames, audits = zip(*(fetch_season(season) for season in args.seasons))
    fixtures = pd.concat(frames, ignore_index=True).sort_values("kickoff_utc")
    if fixtures.duplicated(["kickoff_utc", "home_team", "away_team"]).any():
        raise ValueError("duplicate fixtures across source seasons")
    fixtures.to_parquet(PROC / "premier_league_fixture_times_exploratory.parquet", index=False)
    pd.DataFrame(audits).to_csv(RESULTS / "136_premier_league_fixture_audit.csv", index=False)
    print(pd.DataFrame(audits).to_string(index=False))


if __name__ == "__main__":
    main()
