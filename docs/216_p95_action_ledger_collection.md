# Full p95 action-ledger collection

`src/216_capture_remaining_p95_action_ledgers.py` captures or reuses immutable
post-event Elexon action ledgers for every development p95 proxy-cost period.
It skips an existing raw JSON file, writes a resumable progress audit after
every ten cases, and retries a failed public API request up to three times.

The collection supplies explanatory evidence only. Acceptance and indicative
cashflow data were created after delivery and must not enter the warning model
or daily h=48 forecast.
