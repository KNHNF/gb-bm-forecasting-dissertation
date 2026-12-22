# 229: Provenance of the 1,075 late-vintage EBOCF settlement periods (read-only trace)

Written by an AI assistant, 2026-10-15 ~22:30 BST. Read-only: no code edits, no repair, no sensitivity run, no holdout predictions read, no new metrics. Inputs read: data/processed/h48_sp_target.parquet (223), data/external/elexon_bm_cost_raw.parquet and elexon_bm_cost.parquet (207), results/223_daily_reconciliation.csv, data/processed/f1x_daily_features.parquet (213, dates and completeness flag only), report/repro_pack_daily/feature_manifest.csv.

## VERDICT: DAILY FEATURES AFFECTED. STOP (no repair, no sensitivity run)
This is **not** half-hourly-only. The 207 daily features used by the frozen 228 model contain the late (post-S+2) EBOCF vintage on these dates. **31 feature rows in the daily holdout** (2025-09-28 onward) and **82 rows in the development span** carry it, either directly or through the 7-day sum.

## (a) The 34 settlement dates and 1,075 SPs
Rule: settlement date S may be used only from the last second of London day S+2 (the D-3 cut-off for D = S+3 is 00:00 London of S+3). "Late by" = the latest EBOCF createdDateTime minus the S+2 rule time. On every date, the latest created time is **after the D-3 cut-off** for D = S+3.

| S (settlement date) | late SPs | latest EBOCF created (UTC) | S+2 rule end (UTC) | D-3 cut-off for S+3 (UTC) | late by (h) |
|---|---|---|---|---|---|
| 2019-01-22 | 1 | 2019-01-29 12:59:39+00:00 | 2019-01-24 23:59:59+00:00 | 2019-01-25 00:00:00+00:00 | 109 |
| 2019-08-31 | 1 | 2019-09-03 14:35:02+00:00 | 2019-09-02 22:59:59+00:00 | 2019-09-02 23:00:00+00:00 | 15.6 |
| 2020-01-04 | 1 | 2020-01-07 10:32:32+00:00 | 2020-01-06 23:59:59+00:00 | 2020-01-07 00:00:00+00:00 | 10.5 |
| 2020-05-07 | 1 | 2020-05-13 09:30:28+00:00 | 2020-05-09 22:59:59+00:00 | 2020-05-09 23:00:00+00:00 | 82.5 |
| 2021-05-14 | 1 | 2021-05-19 10:00:16+00:00 | 2021-05-16 22:59:59+00:00 | 2021-05-16 23:00:00+00:00 | 59 |
| 2022-10-30 | 1 | 2022-11-03 16:30:22+00:00 | 2022-11-01 23:59:59+00:00 | 2022-11-02 00:00:00+00:00 | 40.5 |
| 2022-11-02 | 9 | 2022-11-09 11:13:08+00:00 | 2022-11-04 23:59:59+00:00 | 2022-11-05 00:00:00+00:00 | 107.2 |
| 2023-10-16 | 1 | 2023-10-23 09:58:44+00:00 | 2023-10-18 22:59:59+00:00 | 2023-10-18 23:00:00+00:00 | 107 |
| 2024-04-16 | 1 | 2024-04-29 15:38:59+00:00 | 2024-04-18 22:59:59+00:00 | 2024-04-18 23:00:00+00:00 | 256.6 |
| 2025-08-13 | 47 | 2025-12-11 16:30:13+00:00 | 2025-08-15 22:59:59+00:00 | 2025-08-15 23:00:00+00:00 | 2825.5 |
| 2025-08-14 | 48 | 2025-12-11 16:55:28+00:00 | 2025-08-16 22:59:59+00:00 | 2025-08-16 23:00:00+00:00 | 2801.9 |
| 2025-08-15 | 48 | 2025-12-11 17:30:31+00:00 | 2025-08-17 22:59:59+00:00 | 2025-08-17 23:00:00+00:00 | 2778.5 |
| 2025-08-16 | 48 | 2025-12-12 10:39:23+00:00 | 2025-08-18 22:59:59+00:00 | 2025-08-18 23:00:00+00:00 | 2771.7 |
| 2025-08-17 | 48 | 2025-12-12 11:48:38+00:00 | 2025-08-19 22:59:59+00:00 | 2025-08-19 23:00:00+00:00 | 2748.8 |
| 2025-08-18 | 48 | 2025-12-12 12:25:56+00:00 | 2025-08-20 22:59:59+00:00 | 2025-08-20 23:00:00+00:00 | 2725.4 |
| 2025-08-19 | 48 | 2025-12-12 13:20:31+00:00 | 2025-08-21 22:59:59+00:00 | 2025-08-21 23:00:00+00:00 | 2702.3 |
| 2025-08-20 | 48 | 2025-12-12 13:58:56+00:00 | 2025-08-22 22:59:59+00:00 | 2025-08-22 23:00:00+00:00 | 2679 |
| 2025-08-21 | 48 | 2025-12-12 14:37:00+00:00 | 2025-08-23 22:59:59+00:00 | 2025-08-23 23:00:00+00:00 | 2655.6 |
| 2025-08-22 | 48 | 2025-12-12 15:05:53+00:00 | 2025-08-24 22:59:59+00:00 | 2025-08-24 23:00:00+00:00 | 2632.1 |
| 2025-08-23 | 48 | 2025-12-12 15:26:25+00:00 | 2025-08-25 22:59:59+00:00 | 2025-08-25 23:00:00+00:00 | 2608.4 |
| 2025-08-24 | 48 | 2025-12-12 15:47:41+00:00 | 2025-08-26 22:59:59+00:00 | 2025-08-26 23:00:00+00:00 | 2584.8 |
| 2025-08-25 | 48 | 2025-12-12 16:04:05+00:00 | 2025-08-27 22:59:59+00:00 | 2025-08-27 23:00:00+00:00 | 2561.1 |
| 2025-08-26 | 48 | 2025-12-12 16:26:11+00:00 | 2025-08-28 22:59:59+00:00 | 2025-08-28 23:00:00+00:00 | 2537.4 |
| 2025-08-27 | 48 | 2025-12-12 16:40:25+00:00 | 2025-08-29 22:59:59+00:00 | 2025-08-29 23:00:00+00:00 | 2513.7 |
| 2025-08-28 | 48 | 2025-12-12 16:54:20+00:00 | 2025-08-30 22:59:59+00:00 | 2025-08-30 23:00:00+00:00 | 2489.9 |
| 2025-08-29 | 48 | 2025-12-12 17:22:49+00:00 | 2025-08-31 22:59:59+00:00 | 2025-08-31 23:00:00+00:00 | 2466.4 |
| 2025-10-03 | 1 | 2025-10-06 08:15:21+00:00 | 2025-10-05 22:59:59+00:00 | 2025-10-05 23:00:00+00:00 | 9.3 |
| 2025-10-30 | 48 | 2025-11-24 16:57:08+00:00 | 2025-11-01 23:59:59+00:00 | 2025-11-02 00:00:00+00:00 | 545 |
| 2025-10-31 | 48 | 2025-11-24 17:23:35+00:00 | 2025-11-02 23:59:59+00:00 | 2025-11-03 00:00:00+00:00 | 521.4 |
| 2025-11-01 | 48 | 2025-11-24 17:54:59+00:00 | 2025-11-03 23:59:59+00:00 | 2025-11-04 00:00:00+00:00 | 497.9 |
| 2025-11-02 | 48 | 2025-11-25 09:36:25+00:00 | 2025-11-04 23:59:59+00:00 | 2025-11-05 00:00:00+00:00 | 489.6 |
| 2025-11-03 | 48 | 2025-11-25 10:21:41+00:00 | 2025-11-05 23:59:59+00:00 | 2025-11-06 00:00:00+00:00 | 466.4 |
| 2026-01-23 | 1 | 2026-03-20 16:17:38+00:00 | 2026-01-25 23:59:59+00:00 | 2026-01-26 00:00:00+00:00 | 1288.3 |
| 2026-03-27 | 1 | 2026-03-30 10:03:50+00:00 | 2026-03-29 22:59:59+00:00 | 2026-03-29 23:00:00+00:00 | 11.1 |

Totals: 1,075 SPs on 34 dates. 9 scattered dates in 2019-2024 have 1-9 SPs each. **2025-08-13 to 2025-08-29** (17 dates, 815 SPs) were recomputed on 2025-12-11/12. **2025-10-30 to 2025-11-03** (5 dates, 240 SPs) were recomputed on 2025-11-24/25. 2025-10-03, 2026-01-23 and 2026-03-27 have 1 SP each.

## (b) Pipeline path and what 207 stored
- 207 (src/207_fetch_elexon_bm_cost.py) fetched EBOCF from /balancing/settlement/indicative/cashflows/all/{offer|bid}/{date}. That endpoint serves the **current** version only, so 207 stored whatever version existed at fetch time (October 2026).
- **207 stored the LATE version on all 34 dates.** The raw bocf_max_created_utc equals the 223 day-max created time on 34/34 dates, and the 207 daily totals equal the 223 per-SP sums to < GBP 3e-8 on those dates (results/223_daily_reconciliation.csv). The as-of (S+1) vintage is not retrievable from the API.
- **The 207 flag covers them:** created_after_rule is True on all 34 delivery rows D = S+3, and these are the only 34 True rows in elexon_bm_cost.parquet. The flag was recorded but never used to mask features.
- Path: 207 raw (daily) -> 207 features (d3_*, delivery_date = S+3) -> merged by date in src/228 load() (213/F1x supplies the dates, target lags, wind and calendar, and does not itself contain EBOCF) -> the 17-column ridge.
- The 3 features derived from 207 (feature_manifest.csv):
  - d3_elexon_bm_cost_gbp (EBOCF offers + bids + DISBSAD at S = D-3): **affected** on D = S+3 for each of the 34 dates.
  - d3_elexon_bm_cost_7d_sum (sum over S = D-9..D-3): **affected** on D = S+3..S+9 for each date (rolling window).
  - d3_disbsad_cost_gbp: DISBSAD only, not EBOCF, so **not affected by this issue**. DISBSAD has no timestamp, a separate known caveat.
- No other selected column is derived from EBOCF. The 209 system-price columns come from a different endpoint with their own created_after_rule flag; they were not part of this trace.
- The lexon_d3_raw/lexon_d3_scaled baselines in 228 also use d3_elexon_bm_cost_gbp, so they are affected on the same 8 direct holdout rows.

## (c) Affected feature rows (F1x complete rows)
| column | development (<= 2025-09-27) | holdout (>= 2025-09-28) | total |
|---|---|---|---|
| d3_elexon_bm_cost_gbp | 26 | 8 | 34 |
| d3_elexon_bm_cost_7d_sum | 82 | 31 | 113 |
| any EBOCF-derived feature (union) | 82 | 31 | 113 |

Holdout rows with the late vintage directly (d3_elexon_bm_cost_gbp): 2025-10-06, 2025-11-02, 2025-11-03, 2025-11-04, 2025-11-05, 2025-11-06, 2026-01-26, 2026-03-30.
Holdout rows affected through the 7-day sum: 2025-10-06..2025-10-12; 2025-11-02..2025-11-12; 2026-01-26..2026-01-31; 2026-03-30..2026-04-05 (31 rows).
Development rows (82) include the whole of 2025-08-16..2025-09-07 (from the August 2025 recomputation), which feed both the scored development history and the training data of every holdout refit.

## Status
- Per Karan's rule: STOP. No repair and no sensitivity calculation was done. The 228 results stand as produced, but this provenance limitation must be disclosed. Any repair or sensitivity analysis needs Karan's explicit decision.
- The half-hourly target (223) already quarantines these SPs. That remains as documented in docs/222.