# REMIT cut-off feature protocol

The extractor caches one immutable JSON file per REMIT publication day because
the Elexon endpoint limits each request to one day. The cache records raw
messages, not a revised current-state reconstruction.

For a settlement period beginning at `t`, the initial two-hour feature uses
messages published no later than `t - 2 hours`, with event interval overlap at
`t`. When the same `mrid` has several revisions, the latest revision published
by the cut-off is retained before its event status is checked. A later
`Dismissed` or `Inactive` revision therefore removes its earlier active state.

This rule is safe for revisions sharing an `mrid`. Distinct overlapping mRIDs
at the same asset are retained because official REMIT guidance allows separate
notices to coexist. Their unavailable MW is capped at that asset's reported
normal capacity, so the aggregate cannot exceed physical capacity. The feature
also records notice count and same-asset extra-notice count, preserving the
concentration signal for later inspection.

## Smoke result

The first cache batch covered publication dates 13 to 19 October 2024 and
contained 1,012 messages. At 12:00 UTC on 19 October, with a 10:00 UTC
cut-off, the initial rule selected 53 active overlapping messages. Sixteen
selected messages shared an asset with another selected message. The cache
deliberately starts only seven days earlier, so it cannot represent planned
notices published before 13 October. This result is a schema and identity
audit, not a feature value for modelling.
