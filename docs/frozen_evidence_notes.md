# Notes on the frozen evidence

These notes qualify saved files. They change no forecast, outcome, score or hash. Written 21 December 2026.

## Timing

* The cut-off for delivery 21 October 2026 was 20 October at 23:00 UTC, which is London midnight.
* The first selected poll with every period started on 25 October at 11:10 UTC.
* The column `outcome_published_at_utc` holds that poll start time (`src/267_poll_neso_daily_cost.py`). It is the first complete observation in this archive. It is not the exact publication time.
* Protocol 261, deviation D2, records a public NESO update on 25 October at 08:05:36 UTC. That was before the protocol was frozen.

## Two machines

The forecasts ran on a laptop and on a server. Protocol 261, section 6, makes the server file official when it passes its checks. The freeze record lists the files that existed on 25 October. For 24 and 25 October those are the laptop files, so their hashes differ from the official copies here. The hashes for 21, 22 and 23 October match.

## Known faults in the live run

| Fault | Extent | Effect on accuracy |
|---|---|---|
| Training labels stopped on 6 October 2026 | All 38 forecasts used 1,510 rows. On 27 November the age limit was 12 November, 37 days later. The age limit does not prove that a label was available. | [A partial refit](../results/291_fresh_label_sensitivity/README.md) is exploratory. |
| B2 accepted 8 November with 46 of 48 periods | Seven baseline records, 19 to 25 November, share one feed hash and one B2 value. Six were scored. 21 November was excluded. | Unknown. B2 is secondary. B3, B4 and B6 do not use it. |
| NESO reader skipped a year when its download failed (`src/06_reconcile_target.py`) | The 14 November baseline record has 133,273 feed rows. Records on the days around it have 150,839. The gap equals one year, probably 2023-2024. Three saved polls also lack a year: 16 November, 24 November and 12 December. | None found. B2 used the same seven dates and value as 12 to 16 November. No outcome came from the three polls. |
| School holiday input | Development added the national total to the local shares. Live captures read one page of a longer file. | Unknown for the scored sample. [A sensitivity](../results/290_holiday_sensitivity/README.md) is exploratory. |
| Historical wind and solar input | 15 September 2023 lacks periods 1 and 2 for all three fuels. It falls in the warning replay's warm-up. | Unknown. |

## What each check covers

| Check | Covers | Does not cover |
|---|---|---|
| `evidence/frozen_score_14dec2026/verify.py` | Outcome file hash, eight mean absolute errors and eight biases | Dates, arms, timestamps, training freshness and inference. It uses `assert`, so never run it with `python -O`. |
| `scripts/preflight_frozen_evidence.py` | 35 dates, 38 pairs, eight arms, pair hashes, London cut-offs, creation times, the fixed embargo and poll links | Observed period identities, exact publication, source completeness and confidence intervals |
| `scripts/check_feature_leakage.py` | Declared column names | When a value became available |

The `periods` field in the score file is the expected London count. It is not an observed count for the three excluded dates.

## Development warning replay

* The 645 scored dates span 684 calendar days. 39 dates are missing from the matched sample.
* The latest eligible cost was 15 days old on 610 decisions and 16 to 32 days old on 35. The comparison rule can therefore be stale.
* The development history had been inspected before. The replay does not show prospective warning accuracy.
* The text at the top of `src/265_nested_selection_evaluation.py` says that inner training labels end at t-150. The code ends them at t-149 and starts validation at t-134. The 15-day gap holds. The saved fit is unchanged.

## Future input checks

`src/280_live_training_history.py` and `src/294_future_source_guards.py` hold corrections for a later protocol. The frozen capture and forecast scripts do not use them. They were tested on synthetic rows only.
