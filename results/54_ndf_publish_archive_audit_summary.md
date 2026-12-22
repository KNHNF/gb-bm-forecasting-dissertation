# NDF publication-time archive audit

- Raw chunks audited: 1580
- Publication-date coverage: 2022-01-01 to 2026-04-29
- Target-date coverage: 2022-01-02 to 2026-04-30
- Target days with no retained D-1 rows: 1
- Files missing required fields: 1
- Retained settlement-period counts: 0: 1 days, 10: 1 days, 46: 5 days, 48: 1569 days, 50: 4 days

Rule: for each target delivery date, retain the latest NDF value for each settlement period published strictly before 00:00 Europe/London on that date. This is a provenance audit only. It does not build a feature table or run a model.
