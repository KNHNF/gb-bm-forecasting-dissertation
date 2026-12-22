# 226: Audit of NESO Day Ahead Constraint Flows and Limits (publication-time check)

Written by an AI assistant, 2026-10-15. Read-only audit of the NESO Data Portal (CKAN API). No data was saved to the repo.

## Dataset
- Package: `day-ahead-constraint-flows-and-limits` (https://www.neso.energy/data-portal/day-ahead-constraint-flows-and-limits)
- Resource 38a18ec1-9e40-465d-93fb-301e80fd1352 (CSV, datastore active). Checked 2026-10-15: 739,541 rows, 31 constraint groups, half-hourly, `Date_ Time GMT_BST` from 2023-01-01T00:00 to 2026-10-16T23:30.
- Columns: `Constraint Group`, `Date_ Time GMT_BST`, `Limit_MW`, `Flow_MW`. **There is no publish-time, issue-time or version column.**
- Portal notes: "A snapshot of the limits and flows at relevant boundaries at day ahead stage ... will not reflect any changes in the flows following the publication". Update frequency is "Daily (Weekdays)". The file is limited to the past three years plus the current year; data back to 2019 is available on request from the OpenData team.
- The resource is a single file overwritten in place (last_modified 2026-10-15 15:11 UTC). There are no dated vintages.

## Verdict
- **No row-level publication times**, so the strict `available < cutoff` rule cannot be proven from the data.
- The documented process (a day-ahead snapshot, refreshed on weekday afternoons) suggests values for D exist before D's 00:00 London cut-off on weekdays. Weekend and Monday days are probably published on the Friday, but this is **inferred, not verified**.
- Historic rows may have been overwritten. Nothing in the file shows this either way.
- Status: **NOT admissible for the headline screen as is.**

## Options (in order of preference)
1. **Prospective vintage capture:** a scheduled daily download (e.g. 16:00 and 22:00 London) that stores each file with its download time. This gives true as-of data from now on (usable for a live forecast, not for the dissertation backtest).
2. Ask NESO OpenData whether they hold publish logs or dated vintages (and the 2019-2022 history).
3. Sensitivity only: use the series with an assumed publication rule (D-1 15:00 on weekdays, Friday for Sat-Mon), clearly labelled as not as-of. It must not be used in headline results.

## Related datasets seen
- `operational-transparency-forum-network-congestion-data` (resource aa9d4303): weekly boundary capability forecast vs actual (B4/B5, B6, B6a, B7, LE1, B9, EC5, B15, SC ...). It currently holds only 53 rows (2026-04-18 to 2027-04-18) with no publish time, so it is too short for backtesting.
- `24-months-ahead-constraint-limits`: a long-range planning file overwritten in place. Same issue.
- IFA/IFA2/BritNed intraday transfer limits: weekly archived files (dated filenames) could support an as-of rule for the interconnector limits. This is a possible future collector.
