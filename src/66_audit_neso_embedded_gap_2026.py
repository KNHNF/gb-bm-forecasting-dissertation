"""Audit the separately collected 2026 NESO embedded forecast gap."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "embedded_wind_solar"
RESULTS = ROOT / "results"
SOURCE = RAW / "embedded_gap_20260322_20260423_neso_datastore.csv"


def main() -> None:
    frame = pd.read_csv(SOURCE)
    required = {"SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "Forecast_Datetime", "_id"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["SETTLEMENT_DATE"], utc=True).dt.normalize()
    frame["forecast_timestamp_utc"] = pd.to_datetime(frame["Forecast_Datetime"], utc=True)
    eligible = frame.loc[frame["forecast_timestamp_utc"] < frame["date"]].copy()
    selected = eligible.sort_values("forecast_timestamp_utc").drop_duplicates(
        ["date", "SETTLEMENT_PERIOD"], keep="last"
    )
    daily = selected.groupby("date").agg(
        settlement_periods=("SETTLEMENT_PERIOD", "nunique"),
        forecast_timestamp_used=("forecast_timestamp_utc", "max"),
    )
    expected = pd.date_range("2026-03-22", "2026-04-23", freq="D", tz="UTC")
    audit = pd.DataFrame({"date": expected}).merge(
        daily.reset_index(), on="date", how="left"
    )
    audit["settlement_periods"] = audit["settlement_periods"].fillna(0).astype(int)
    audit["complete_day"] = audit["settlement_periods"].isin([46, 48, 50])
    audit.to_csv(RESULTS / "66_neso_embedded_gap_2026_audit.csv", index=False)
    summary = pd.DataFrame([{
        "raw_rows": len(frame),
        "eligible_rows": len(eligible),
        "selected_rows": len(selected),
        "expected_days": len(expected),
        "complete_days": int(audit["complete_day"].sum()),
        "missing_or_irregular_days": int((~audit["complete_day"]).sum()),
        "first_date": audit["date"].min().date().isoformat(),
        "last_date": audit["date"].max().date().isoformat(),
    }])
    summary.to_csv(RESULTS / "66_neso_embedded_gap_2026_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(audit.loc[~audit["complete_day"]].to_string(index=False))


if __name__ == "__main__":
    main()
