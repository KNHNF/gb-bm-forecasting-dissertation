# REMIT intraday source audit

Elexon `datasets/REMIT` returns `publishTime`, `revisionNumber`, event start
and end times, event status, unavailable capacity and fuel type. A publication
window from 13 October 2024 remained available when queried on 14 October
2026, showing that the endpoint retains historic messages.

REMIT passes the schema and historic-retention checks for a two-hour warning.
It is not yet approved for model fitting. The feature builder must first:

1. select only messages with `publishTime` no later than each cut-off;
2. retain events overlapping the future settlement period;
3. remove notices that were dismissed, inactive or superseded using only
   messages known at that same cut-off;
4. produce per-period unavailable MW and fuel-class summaries; and
5. test coverage and false-alert effects on development dates only.

The API's `createdTime` can appear later than `publishTime` in historic
responses. The admissibility rule therefore uses `publishTime`, not
`createdTime`.
