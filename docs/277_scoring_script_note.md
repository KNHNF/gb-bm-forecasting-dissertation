# 277: Prospective scoring script (src/277), tested on synthetic outcomes

Written 1 November 2026. Implements docs/261 v6 (frozen, tag `protocol-261-v6-frozen`) section 4 to 6. No real outcome value was read or printed while building it; the tests generate their own fake outcomes. No existing src/2xx file, no src/207 file and no file in the frozen forecast manifest was changed.

## How to run
Tests (synthetic only, 29 tests):

```bash
venv/Scripts/python.exe -m pytest tests/test_score_protocol261.py -q
```

Real run, once, on or after 5 December 2026 (by Karan, not before the analysis window):

```bash
venv/Scripts/python.exe src/277_score_protocol261.py --outcomes <outcomes.csv> --tag dissertation_look
```

Options: `--forecast-dir` (default `results`), `--start` / `--end` (default 2026-10-21 to 2026-11-27, the dissertation sample), `--out-dir` (default `results`), `--block` (bootstrap block length, default 7). The script refuses to run before 5 December 2026 UTC. There is no command-line override: `allow_early` exists only as a function argument for tests, and the JSON records it. A real run (allow_early false) is refused if any earlier `277_protocol261_score_*.json` in the out-dir came from a real run, whatever its tag, so the formal test is run once; synthetic runs do not block it. An existing file with the same tag is never overwritten. Outputs: `277_protocol261_score_<tag>.json` and `277_protocol261_daily_<tag>.csv`.

## Input format
Outcomes CSV, one row per settlement date: `delivery_date` (YYYY-MM-DD), `official_neso_daily_cost_gbp`, `n_periods` (settlement periods held in the feed). Optional: `outcome_published_at_utc` (timezone-aware; rejected if before the end of the delivery day, as in src/246) and `first_poll_sha256` (copied to the daily CSV). Forecasts come from `results/244_prospective_clean_forecast_D.json` and `results/271_prospective_baselines_D.json`.

## What it does
- Flow table for every date in the range: scored, missed (no forecast file, or created at or after the London D0 cut-off), incomplete (no valid baseline file), unpublished (no outcome row, or period count not equal to 46, 48 or 50 by London calendar). Nothing is backfilled or repaired; excluded days are listed with the reason.
- Clock-change days: expected periods come from the London calendar (25 Oct 2026 is 50, 29 Mar 2026 was 46). A 50-period day with 48 periods in the feed is unpublished. Clock-change days stay in the primary score and are also shown separately.
- Primary: absolute error in GBP per day; fixed-sequence H1 (B6), H2 (B4), H3 (B3), one-sided fixed-b Diebold-Mariano, Bartlett kernel, b = 1.0, critical value 3.77. A hypothesis is tested only if the previous one rejected. Formal tests need n >= 10; below that the output reports statistics but `tested` is false and `rejects` is null.
- Secondary: b = 0.25 statistic (critical 2.18), moving-block bootstrap 95% interval for the MAE ratio (block 7, 4000 resamples, seed 261), MAE ratio without the three largest Ridge-loss days, RMSE, bias, over and under counts and mean sizes for every arm, B2 error by age, fallback-day counts, clock-change days.
- Fallback arms: taken from the `fallback` flag in the baseline file, scored with the B1 value saved there.

## Assumptions to check before the real run
1. Bootstrap block length is 7, decided by Karan on 1 November 2026 before any outcome was read. docs/261 says "block-bootstrap" without a length and the power work used block 14, but with about 38 scored days a block of 14 gives only about 3 blocks. The interval is secondary and never drives a rejection. `--block` overrides it and the value is recorded in the JSON.
2. The machine rule (server file official if it passes src/269) is not applied here: point `--forecast-dir` at a folder holding the official file for each date. Run src/269 separately.
3. The DM statistic uses the unscaled long-run variance, bandwidth M = n, no small-sample correction. The 3.77 and 2.18 constants are taken from the protocol and not re-derived here; the test only checks the statistic against an independent formula, not the critical values.
4. The Ridge arm has no fallback flag in the 244 file, so Ridge fallback cannot be detected from the files.
5. Secondary details: the three-largest-loss-days ratio ranks days by the absolute error of the Ridge arm and drops those same days from both arms (ties by row order). Duplicate outcome rows are sorted by `outcome_published_at_utc` (earliest kept) and the number dropped is recorded. Undefined statistics (constant loss differential, fewer than 2 days, zero benchmark loss) are written as null with a reason, never NaN. `script_sha256` in the JSON is computed after normalising CRLF to LF, so on Windows it will not equal a plain hash of the file.
6. Version note: the protocol says the script is frozen at the same commit and run once per look. This file is new and not part of the freeze commit; its first commit should be recorded as a dated post-freeze addition (it changes no hypothesis, arm, metric, test or sample rule).

## Not built (protocol sections that need more inputs)
Top-decile (high-cost) days table (needs the training-window costs), the Murphy diagram, the B5 comparison, shadow arms S1 to S4, the revision sensitivity against the latest outcome vintage, and the appendix table of rehearsal days.

## Vintage-leakage diff (docs/268): not built, what is missing
Needs network and live material that this session did not touch. Missing pieces:
1. A write-once script (docs/268 suggested src/269, which is now the verifier, so use the next free number) that, for each live manifest from 21 Oct onward and at least D+2, rebuilds each feature with the development function and compares it with the live manifest value and availability time, writing source, D, live_value, rebuilt_value, abs_diff, rel_diff, live_available_at_utc, rebuilt_available_at_utc.
2. Per-source rebuild entry points to import: src/210 (WINDFOR), src/217 (DGWS), src/218 (NDF), src/197 (DC), src/199 (interconnector trades), src/206 (gas SAP), src/200 (school holidays). Each needs a check that the function can be called for one date without refetching the full history.
3. The live values to compare: `data/raw/prospective_clean_source_payloads/D/*.manifest.json` (six manifests per day, on each machine; 22 and 23 Oct server-only, see D7).
4. The DC history-CSV values against the development availability rule, and the interconnector timezone check (BST) that docs/268 lists as unverified.
5. The impact step (section 4 of docs/268): refit nothing, swap the live-style value into the Ridge forecast on live days and report the change in GBP and as a share.
This does not need any outcome value, so it can be done before the analysis window.
