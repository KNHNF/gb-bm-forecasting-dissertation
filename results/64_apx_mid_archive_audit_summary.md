# APX day-ahead Market Index Data archive audit

- Raw chunks audited: 1641
- Delivery-date coverage: 2022-01-01 to 2026-06-30
- APX period-count distribution: 3: 1 days, 45: 1 days, 46: 6 days, 47: 8 days, 48: 1622 days, 50: 4 days
- Days with missing APX prices or duplicate date-period keys: 0
- Exact UTC-boundary duplicates removed from derived audit view: 1640
- Conflicting UTC-boundary duplicates: 0

Rule: retain APXMIDP records by converting the source startTime from UTC to Europe/London, then group into local delivery dates. This restores the two half-hours that the API labels under the prior UTC settlement date during British Summer Time. Exact repeated UTC boundary records are retained once in the derived audit view; raw chunks remain unchanged.

Timing limitation: MID stream records do not expose a publication timestamp. APX is treated only as a candidate day-ahead source until the day-ahead publication convention is documented separately. This audit does not build a feature table or run a model.
