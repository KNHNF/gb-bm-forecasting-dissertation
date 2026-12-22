# 222: Per-settlement-period (h=48) target design (DRAFT, not built)

Status: a design only, written by an AI assistant on 2026-10-15. Nothing here is implemented, and nothing touches the holdout. It complements docs/155_h48_data_contract.md, which defines h=48 as forecasting all 48 half-hour settlement periods (SPs) of delivery day D at the `headline_london_D0` cut-off.

## 1. Why a new target is needed
The NESO daily balancing cost (the current headline target) only exists at daily resolution and is published 9-15 days late. No official NESO per-SP cost series exists with the same definition. A per-SP target therefore has to come from Elexon settlement data and is a *different quantity*. It must be reported as a secondary target, reconciled to the daily headline.

## 2. Candidate per-SP targets (ranked)
| Rank | Target | Source (already fetched) | Pros | Cons |
|---|---|---|---|---|
| 1 | SP BM cost = EBOCF offer + bid cashflow + DISBSAD cost | data/external/elexon_bm_cost_raw.parquet (207) | Daily sum reconciles to NESO (r=0.997, ratio 1.019 in 207) | Excludes NESO non-BM costs; S+1 data revised at later runs |
| 2 | System price (SSP=SBP) per SP | elexon_system_prices_raw.parquet (209) | Clean, complete, 0 quarantined | A price, not a cost; heavy tails |
| 3 | Net imbalance volume (NIV) per SP | 209 raw | Physical driver of cost | Indirect |
Recommendation: rank 1 as the primary h=48 target, with rank 2 as a robustness target.

## 3. Definition (rank 1)
- y[D, sp] = sum over BM units of EBOCF (offers + bids, GBP) for SP sp of D + DISBSAD cost for (D, sp), excluding the GBP 99,999 placeholder rows exactly as 207 does. Use the same settlement data vintage that 207 uses (to be confirmed from its raw creation-time columns), and record the vintage per row.
- Clock-change days have 46 or 50 SPs. Keep the native SP index and pad or mask to 50 with an `sp_valid` flag. Never resample.
- Daily reconciliation: sum over sp of y[D, sp] must equal the 207 daily value for D (a test asserts |diff| < GBP 1).

## 4. Cut-off and feature rules
- Forecast issued at 00:00 Europe/London of D for SPs 1..48(±2) of D. The same strict `available < cutoff` rule as docs/155.
- Lagged target features: the per-SP cost is only safe from D-3 (the S+1 run lands about 23:15 UTC, after the BST cut-off). Use y[D-3, sp], the same-SP mean over D-9..D-3, and the D-3 daily total.
- Per-SP exogenous features with SP resolution and publish times: 210 WINDFOR (earliest), 217 DGWS solar/wind (about 16:45 UTC D-1), 218 NDF (latest issue before the cut-off), and calendar/SP-of-day/clock-change flags. Daily-only sources (207/209 daily, 208 lag 14) are broadcast to all SPs.
- Never use audit_* or the latest-issue (NOT_ASOF) columns.

## 5. Split and evaluation
- Use the same daily split as the daily headline. The h=48 holdout is the SPs of the last 365 complete days (the same calendar days), so no day leaks between targets. Development rolling origin uses 30-day refits, as in 214.
- Metrics: per-SP MAE/RMSE, plus daily-aggregated MAE (sum of 48 forecasts vs the daily total) so h=48 can be compared with the daily model. Pinball loss at q = 0.1/0.5/0.9 if quantile models are used.
- DM tests on daily-aggregated losses (to avoid within-day dependence inflating significance), with Holm across variants.
- Benchmarks: same-SP value at D-3, same-SP 7-day mean, and the daily model's forecast split by a D-3 SP profile.

## 6. Data volumes and feasibility
About 3,100 days x 48 SPs ≈ 150k rows. All inputs except NDF already cover 2018-04 onwards (NDF from late 2021). The build is a pivot of existing raw files plus feature joins; no new downloads are required.

## 7. Open questions for Karan
1. Is a non-NESO (Elexon-based) per-SP target acceptable as a secondary target in the dissertation?
2. Which settlement run should be used (the run 207 used vs a later RF run)? The later runs are more accurate but not available in real time.
3. Heavy tails: model in levels, with an asinh transform, or as a two-part (spike/no-spike) model?

## 8. Files to create when approved
src/223_build_h48_sp_target.py (target + reconciliation test), src/224_screen_h48.py, tests/test_h48_sp_target_asof.py, data/processed/h48_sp_target.parquet, results/224_*.

## 9. DECISIONS (Karan, binding, recorded 2026-10-15 by an AI assistant)
- **Target name:** "Elexon-derived indicative BM cost" (`elexon_indicative_bm_cost_gbp`). It must never be called the NESO balancing cost.
- **Definition:** settlement-period EBOCF offers + bids + DISBSAD cost, using the S+1 indicative vintage that is safely available at the D-3 cut-off (EBOCF rows with createdDateTime <= the last second of London day S+2). SPs with later-created rows are quarantined. The 99,999 GBP/MWh DISBSAD placeholders are excluded (the same rule as 207).
- **Later RF runs** may appear only as a retrospective reconciliation column (`rf_reconciliation_gbp`), never as the target. The open API currently has no per-SP RF series for these cashflows, so the column is NaN.
- **Target build:** src/223_build_h48_sp_target.py (built), tests/test_h48_sp_target_asof.py. Its tests check that the daily sum reconciles to 207, the as-of/lag rule, the placeholder quarantine, and that DST days have 46/50 SPs.
- **Primary model (when built later):** ONE continuous regression on an asinh-transformed target. **Spike warning is a separate auxiliary task.** No two-stage (spike/no-spike) model unless it wins a comparison against the continuous model that is pre-specified and run on rolling development data only.
- **Not yet allowed:** building or running src/224 (h=48 screen) and any access to the half-hourly holdout. The holdout is the SPs of the same calendar days as the daily holdout (2025-09-28 onward).
- Sections 2-3 and 8 above are superseded where they conflict (the filenames are now src/223 built, src/224 reserved).
