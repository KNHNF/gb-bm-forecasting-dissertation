# APX raw provenance and completeness audit

Generated: 2026-09-08T17:36:40.028673+00:00

## Scope

- Raw chunk files: 1,641
- Requested delivery-date range: 2022-01-01 to 2026-06-29
- Raw fields observed: dataProvider, dataset, price, settlementDate, settlementPeriod, startTime, volume
- `local_file_modified_utc` is a local filesystem timestamp. It is useful for reproducibility only and is not evidence of the historical APX publication time.
- No source publication timestamp, version identifier or revision history is present in these raw records.

## Outputs

- `results/70_apx_raw_manifest.csv`: one SHA-256 hash and local-file timestamp per immutable raw chunk.
- `results/70_apx_incomplete_delivery_days.csv`: processed APX delivery dates whose unique settlement-period count differs from the expected 46, 48 or 50 periods for that London calendar day, or which contain a missing price.

## Result

- Delivery dates requiring review: 11
- These records establish exactly which local raw files were used. They do not remove the unresolved historic-vintage limitation. The APX feature remains sensitivity-only until Elexon confirms whether the historic MID archive retains the original day-ahead publication snapshot and whether revisions are possible.
