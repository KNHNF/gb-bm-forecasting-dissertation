# 227: Daily forecasting protocol reset and frozen final specification

Author: Grok Bot, for Karan Homayounfar (binding decisions given 2026-10-15). Written and hashed BEFORE any access to the new holdout.
Status: FROZEN. Changing anything below after the freeze timestamp recorded in DISSERTATION_STATUS.md invalidates the confirmation run.

## 1. Retired protocol
- The earlier daily protocol (src/134 and src/141; holdout = last 365 F1 feature-complete days, from 2025-01-29) is **retired**.
- Reason: its feature set used the NESO daily cost at lag 1 (`cost_lag1_gbp`, and also lag 7). The NESO daily balancing cost is published 9-15 days after delivery, so a D-1 value is not available at the forecast cut-off. It is an **oracle input**.
- So the old **D-1 NESO persistence baseline is not operational**. It may only be shown as `oracle_lag1` for context, clearly labelled, and is never used in significance tests or claims.
- All screening results from src/212, 214, 220 and 225 were development-only and are not headline results.

## 2. Target
`neso_daily_cost_gbp`: NESO daily balancing cost (GBP) for delivery date D, from data/processed/neso_daily_features.parquet via data/processed/f1x_daily_features.parquet (src/213).

## 3. Cut-off rule (`cutoff_rule = headline_london_D0`)
- The forecast for delivery date D is issued at **00:00 Europe/London at the start of D**: 23:00 UTC on D-1 during BST, 00:00 UTC during GMT. DST is handled with tz-aware conversion (`tz_localize("Europe/London")`, then `tz_convert("UTC")`).
- A record is usable only if its availability time is **strictly earlier** than the cut-off (`available < cutoff`).
- Date-level sources dated X are available from 23:59:59 London on day X (the last second), so they are usable for D >= X+1 unless a stricter rule applies.
- **D-3 rule for 207 and 209:** Elexon EBOCF/DISBSAD (207) and system prices/NIV (209) for settlement date S are used only for D >= S+3. The S+1 EBOCF recomputation lands about 23:15 UTC on S+1, which is after the BST cut-off (23:00 UTC), so S+2 is not safe.
- NESO daily cost lags are at least 14 days (publication delay 9-15 days).

## 4. Frozen split
- **All model and feature decisions use data up to and including 2025-09-27 only** (the development period).
- **2025-09-28 onward is the final holdout** (the last 365 `is_feature_complete_x` days in F1x, through 2026-10-06). It is untouched until ONE final confirmation run (src/228). There are no re-runs or tuning after seeing the results.

## 5. Selected daily feature set (exact column names, 17 features)
- 213 baseline (8): `cost_lag14_gbp`, `cost_lag21_gbp`, `cost_lag14_7d_mean_gbp` (mean of lags 14-20), `wind_da_earliest_mw` (210 day-ahead wind forecast, earliest WINDFOR issue before the cut-off), `dow_sin`, `dow_cos`, `month_sin`, `month_cos`.
- 207 (3): `d3_elexon_bm_cost_gbp`, `d3_elexon_bm_cost_7d_sum`, `d3_disbsad_cost_gbp`.
- 209 (3): `d3_ssp_mean`, `d3_sbp_max`, `d3_niv_abs_mean_mwh`.
- 217 DGWS (3): `da_solar_mean_mw`, `da_solar_peak_mw`, `da_wind_dgws_mean_mw` (latest Day-ahead DGWS issue per SP with publishTime < cut-off; revision audit in src/221).
- Never used: any `audit_*` or `*_NOT_ASOF` columns, `cost_lag1_gbp`, `cost_lag7_gbp`, src/116 REMIT, 218, 219, 225 REMIT, NESO DA constraint flows/limits.

## 6. Model (fixed as in the src/220 screen)
`sklearn.pipeline.make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=numpy.logspace(-2, 4, 25)))`, target in GBP levels, no transform. The alpha is chosen by RidgeCV's built-in efficient leave-one-out CV **inside each training window only** (this selection is part of the fixed spec, not tuning). scikit-learn version from the repo venv. Deterministic (no random seed needed).

## 7. Refit scheme (pre-specified for the holdout)
- Expanding window and 30-day refit blocks, as in the 214/220 screens.
- Block starts are 2025-09-28, then every 30 days, over the holdout days.
- Publication-lag guard (operational): each refit trains only on target dates **<= block start - 15 days**, because NESO costs are published up to 15 days late. All training data for the first block are therefore <= 2025-09-27 (in fact <= 2025-09-13). Later blocks add newly published holdout targets as they would arrive in real time. This is pre-specified here and is not tuning.
- Training starts from the first complete F1x row (2018-04-19).

## 8. Baselines for the confirmation run (operational only)
1. `naive_neso_lag14`: NESO cost at lag 14 (`cost_lag14_gbp`).
2. `elexon_d3_raw`: `d3_elexon_bm_cost_gbp`.
3. `elexon_d3_scaled`: `d3_elexon_bm_cost_gbp` x k, with k = sum(NESO cost) / sum(d3 Elexon cost) over the same training rows as each refit.
4. `ridge_213_baseline`: the same ridge on the 8 baseline columns only.
5. `bsuos_monthly_forecast`: NESO monthly BSUoS forecast daily cost (`bsuos_fc_daily_cost_gbpm` x 1e6, from src/204), included only if timestamp-valid (`source_available_at_utc < cutoff_utc` and `backfill_vintage == False`) on >= 95% of holdout days. Otherwise it is reported as excluded. Its scope (all BSUoS-recoverable costs) is wider than the NESO daily balancing cost, so it is a benchmark only.
- Context only (not tested): `oracle_lag1` = `cost_lag1_gbp` (NOT operational).

## 9. Metrics and tests
MAE and RMSE (GBP) on holdout days where the target is present. Diebold-Mariano on squared-error differentials (selected model vs each operational baseline), Newey-West variance with lag 7, two-sided normal p-values, Holm correction across the operational baselines.

## 10. Filenames
- Released (unused, free for anyone): `src/215_*`, `results/215_*`, `data/processed/215_*`; `src/224_*` is reserved but must NOT be built yet (h=48 screen).
- Grok Bot files (Codex should avoid): src/212-214, 217-221, 223, 225, 228; tests/test_screen_fast_cost_sources.py, test_f1x_asof.py, test_screen_long_window.py, test_new_sources_217_219_asof.py, test_screen_new_sources_on_best.py, test_dgws_revision_audit.py, test_screen_remit_on_best.py, test_final_daily_confirmation.py, test_h48_sp_target_asof.py; docs/222, 226, 227; data/processed/f1x_daily_features.*, 212_*, 214_*, 220_*, 225_*, 228_*, h48_sp_target*; data/external/elexon_solar_wind_forecast*, elexon_demand_forecast*, interconnector_flows*, dgws_revision_audit*, audit/221_dgws_raw/; results/212_*, 214_*, 220_*, 221_*, 223_*, 225_*, 228_*.
- Codex-owned (not touched): src/216, the spike-atlas files, HANDOFF.md, and everything else.
