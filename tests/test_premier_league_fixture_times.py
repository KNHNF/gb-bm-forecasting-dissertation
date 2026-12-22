import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location(
    "premier_league_fixtures", ROOT / "src" / "136_fetch_premier_league_fixture_times.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_parse_fixtures_converts_london_kickoff_to_utc_and_discards_results():
    source = pd.DataFrame({
        "Date": ["16/08/2024"],
        "Time": ["20:00"],
        "HomeTeam": ["Man United"],
        "AwayTeam": ["Fulham"],
        "FTHG": [1],
    })

    parsed = module.parse_fixtures(source, "2425", "https://example.test", "2026-10-13T00:00:00+00:00")

    assert parsed.loc[0, "kickoff_utc"] == pd.Timestamp("2024-08-16T19:00:00Z")
    assert "FTHG" not in parsed.columns
    assert parsed.loc[0, "admissibility"] == "exploratory_actual_fixture_time"
