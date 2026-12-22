"""Build a leakage-safe settlement-period event registry for spike research."""

from pathlib import Path

import holidays
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def last_sunday(year: int, month: int) -> pd.Timestamp:
    end = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return end - pd.Timedelta(days=(end.dayofweek + 1) % 7)


def calendar_events(dates: pd.Series) -> pd.DataFrame:
    dates = pd.Series(pd.to_datetime(dates).dt.normalize().unique()).sort_values()
    years = range(dates.dt.year.min(), dates.dt.year.max() + 1)
    england_holidays = holidays.UnitedKingdom(years=years, subdiv="ENG")
    rows = []
    for date in dates:
        name = england_holidays.get(date)
        if name:
            rows.append({"event_id": f"bank_holiday_{date.date()}", "event_type": "bank_holiday", "event_name": str(name), "start_date": date, "end_date": date + pd.Timedelta(days=1), "known_before_delivery": True, "source": "holidays.UnitedKingdom(subdiv=ENG)"})
        if date in {last_sunday(date.year, 3), last_sunday(date.year, 10)}:
            rows.append({"event_id": f"dst_{date.date()}", "event_type": "dst_transition", "event_name": "daylight-saving transition", "start_date": date, "end_date": date + pd.Timedelta(days=1), "known_before_delivery": True, "source": "UK daylight-saving calendar rule"})
    return pd.DataFrame(rows)


def expand_to_settlement_periods(events: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    base = features[["settlementDate", "settlementPeriod"]].drop_duplicates().copy()
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    rows = []
    for event in events.itertuples(index=False):
        matched = base.loc[(base["settlementDate"] >= event.start_date) & (base["settlementDate"] < event.end_date)].copy()
        matched["event_id"] = event.event_id
        matched["event_type"] = event.event_type
        matched["event_name"] = event.event_name
        matched["known_before_delivery"] = event.known_before_delivery
        matched["source"] = event.source
        rows.append(matched)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    features = pd.read_parquet(PROC / "features.parquet")
    events = calendar_events(features["settlementDate"])
    periods = expand_to_settlement_periods(events, features)
    events.to_parquet(PROC / "event_registry_calendar.parquet", index=False)
    periods.to_parquet(PROC / "event_registry_calendar_settlement_periods.parquet", index=False)
    pd.DataFrame([{
        "calendar_events": len(events), "settlement_period_event_rows": len(periods),
        "event_types": ", ".join(sorted(events["event_type"].unique())),
        "football_events_included": False,
        "reason": "historical fixture schedule-vintage data not yet verified",
    }]).to_csv(RESULTS / "138_event_registry_audit.csv", index=False)
    print(f"saved {len(events)} calendar events and {len(periods)} settlement-period event rows")


if __name__ == "__main__":
    main()
