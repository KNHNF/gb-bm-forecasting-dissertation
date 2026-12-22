"""Strict input checks for a future protocol. Not wired into the frozen chain (200, 217, 244, 255 to 258, 271).

Uses the London calendar rule from src/282, so run from the repository root. Makes no requests: the caller supplies the page reader.
"""
import importlib.util
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
FUELS = ("Solar", "Wind Onshore", "Wind Offshore")
HOLIDAY_TOLERANCE = 0.001


@lru_cache
def load(number):
    path, = SRC.glob(f"{number}_*.py")
    spec = importlib.util.spec_from_file_location(f"guard{number}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strict_daily_target(periods, before):
    """src/14 output with completeness decided by exact London period IDs and finite components."""
    target, shadow = load(14), load(282)
    daily = target.build_daily_target(periods)
    feed = periods.assign(neso_total=periods[target.COMPONENTS].sum(axis=1, skipna=False))
    complete = shadow.eligible_feed(feed, pd.Timestamp(before)).SETT_DATE.unique()
    daily["is_complete_settlement_day"] = daily["date"].isin(complete)
    return daily


def check_generation_periods(rows, day):
    """Each fuel needs every London period of the day exactly once. Run on the admissible vintage only."""
    expected = list(range(1, load(282).periods(pd.Timestamp(day)) + 1))
    for fuel in FUELS:
        part = rows[rows["psrType"] == fuel]
        if sorted(part["settlementPeriod"]) != expected:
            raise ValueError(f"{fuel}: periods do not match the London day {pd.Timestamp(day).date()}")
        if not pd.to_numeric(part["quantity"], errors="coerce").map(math.isfinite).all():
            raise ValueError(f"{fuel}: non-finite quantity")


def holiday_share(rows, day, authorities, no_holiday_ranges=()):
    """Weighted sum over local authorities. The published Total row is a cross-check and never an addend."""
    day = pd.Timestamp(day)
    rows = rows[pd.to_datetime(rows["Date"]).dt.normalize() == day]
    if rows.empty:
        if any(pd.Timestamp(a) <= day <= pd.Timestamp(b) for a, b in no_holiday_ranges):
            return 0.0
        raise ValueError(f"{day.date()} is absent and is not a documented no-holiday date")
    if rows["Local_Authority"].duplicated().any():
        raise ValueError("Repeated authority")
    weighted = pd.to_numeric(rows["Multiplier"], errors="coerce") * pd.to_numeric(rows["School_Holiday"], errors="coerce")
    if not weighted.map(math.isfinite).all():
        raise ValueError("Non-numeric holiday row")
    national = rows["Local_Authority"] == "Total"
    if set(rows.loc[~national, "Local_Authority"]) != set(authorities):
        raise ValueError("Authority coverage differs from the expected list")
    share = float(weighted[~national].sum())
    if not 0 <= share <= 1 + HOLIDAY_TOLERANCE:
        raise ValueError(f"Holiday share {share} is outside 0 to 1")
    if abs(pd.to_numeric(rows.loc[~national, "Multiplier"]).sum() - 1) > HOLIDAY_TOLERANCE:
        raise ValueError("Authority weights do not sum to 1")
    if national.any() and abs(share - float(weighted[national].iloc[0])) > HOLIDAY_TOLERANCE:
        raise ValueError("Local sum disagrees with the published Total")
    return min(share, 1.0)


def read_all(read_page, limit=32_000):
    """Read every CKAN record. read_page(offset, limit) returns the `result` object, which may hold fewer rows than asked."""
    records, total = [], None
    while total is None or len(records) < total:
        page = read_page(len(records), limit)
        if total not in (None, page["total"]):
            raise ValueError("Record total changed between pages")
        total = page["total"]
        if not page["records"] and len(records) < total:
            raise ValueError(f"Source stopped at {len(records)} of {total} records")
        records += page["records"]
    if len(records) != total or len({r["_id"] for r in records}) != total:
        raise ValueError("Repeated or surplus records")
    return records
