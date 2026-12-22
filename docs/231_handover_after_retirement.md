# 231: Handover after retirement of 228 (short)

Written by an AI assistant, 2026-10-15 ~22:40 BST. Built from existing files only; no new computation.

## 1. Contaminated features and baselines
- Features: d3_elexon_bm_cost_gbp and d3_elexon_bm_cost_7d_sum (src/207). The vintage is not reconstructible; evidence is in docs/229.
- Affected 228 baselines: lexon_d3_raw and lexon_d3_scaled (both use d3_elexon_bm_cost_gbp; the scale factor k is fitted on training rows that include affected dates). The selected_ridge_227 model uses both features.
- Not affected by this issue: d3_disbsad_cost_gbp (DISBSAD only), but see §3.

## 2. Affected dates (from docs/229)
- 34 source settlement dates: 2019-01-22, 2019-08-31, 2020-01-04, 2020-05-07, 2021-05-14, 2022-10-30, 2022-11-02, 2023-10-16, 2024-04-16, 2025-08-13..2025-08-29 (17 dates), 2025-10-03, 2025-10-30..2025-11-03 (5 dates), 2026-01-23, 2026-03-27. In total 1,075 SPs.
- Holdout feature rows: 8 direct (2025-10-06, 2025-11-02..06, 2026-01-26, 2026-03-30) and 31 via the 7-day sum (2025-10-06..12, 2025-11-02..12, 2026-01-26..31, 2026-03-30..04-05).
- Development feature rows: 26 direct and 82 via the 7-day sum (union 82), including 2025-08-16..2025-09-07.
- Training rows affected in each holdout refit: **not computed.** 229 records only development totals. Since every refit trains on all rows up to block start - 15 days, all 82 development rows (plus any holdout rows that are by then in the training window) enter every refit, but per-refit counts were not recorded.

## 3. Cut-off validity of every source (existing evidence only)
| source / columns | classification | evidence file(s) | notes |
|---|---|---|---|
| 207 EBOCF (d3_elexon_bm_cost_gbp, _7d_sum) | **invalid** (as stored) | docs/229; data/external/elexon_bm_cost.meta.json (share_days_created_after_rule 0.0109) | the endpoint serves the latest version only; post-cut-off versions proven on 34 dates; others unprovable |
| 207 DISBSAD (d3_disbsad_cost_gbp) | assumed valid / unverified | src/207 docstring; elexon_bm_cost.meta.json ("DISBSAD no timestamp") | **no timestamp at all**; availability by D-3 is assumed |
| 209 SSP/SBP/NIV (d3_ssp_mean, d3_sbp_max, d3_niv_abs_mean_mwh) | assumed valid / unverified (likely the same defect) | src/209 docstring; data/external/elexon_system_prices.meta.json (share_days_created_after_rule 0.0112) | **S+1 recalculation (observed up to ~23:45 UTC on S+1)**; the endpoint stores the latest createdDateTime only; 1.12% of days hold a version created after the rule; no vintage audit was done |
| 210 WINDFOR earliest (wind_da_earliest_mw) | demonstrably valid (publish-time evidence) | src/210 docstring; data/external/elexon_fuel_and_wind.meta.json; tests/test_elexon_fuel_and_wind_asof.py | per-row publishTime < cut-off asserted; the earliest issue is by construction not revised; no separate vintage audit |
| 210 FUELHH (fuel mix, not in the final set) | assumed valid / unverified | src/210 docstring | publishTime per period; revisions of the stored values not audited |
| 213 NESO cost lags (cost_lag14_gbp, cost_lag21_gbp, cost_lag14_7d_mean_gbp) | assumed valid / unverified | docs/227 §3; src/213 docstring | no publish timestamps; relies on the earlier 9-15-day delay finding; **a 15-day delay would make lag 14 unavailable on some days**; NESO revisions are not tracked |
| calendar (dow_*, month_*) | demonstrably valid | src/213 | deterministic |
| 217 DGWS (da_solar_mean_mw, da_solar_peak_mw, da_wind_dgws_mean_mw) | demonstrably valid (vintage audit) | data/external/audit/221_dgws_raw/ (README, per-day CSV, raw JSON, pytest log); src/221 | stratified 50-day audit: strong evidence but not proof that no revision anomaly ever existed; relies on publishTime being truthful |
| 208 NESO constraint breakdown | assumed valid / unverified | data/external/neso_constraint_breakdown.meta.json ("lag unverified") | not in the final set |
| 218 NDF demand forecast | demonstrably valid (publish-time evidence) | src/218 docstring; tests/test_new_sources_217_219_asof.py | per-issue publishTime; not in the final set |
| 219 interconnector flows (FUELHH INT*) | assumed valid / unverified | src/219 docstring | the same FUELHH revision caveat; not in the final set |
| 204 NESO monthly BSUoS forecast (benchmark) | demonstrably valid for non-backfilled vintages (conservative upload-time evidence); invalid for backfilled ones | src/204 docstring; data/external/bsuos_forecast_vintages.parquet (ackfill_vintage) | the CKAN upload time is used as availability; files bulk-loaded on 2021-01-07 are flagged |
| 223 half-hourly target | quarantines late SPs; RF column empty | docs/222 §9; data/processed/h48_sp_target.meta.json | secondary target; built from the same latest-only endpoint |
| REMIT point-in-time (172-174 outputs) | demonstrably valid (publish-time evidence) | src/172 (publishTime <= cut-off, latest revision as of then); src/225 docstring | not in the final set |
| REMIT daily (src/116) | invalid | src/116 docstring (final revisions) | |
| old F1 cost_lag1_gbp / cost_lag7_gbp | invalid (oracle) | docs/227 §1 | |
| NESO DA constraint flows/limits | invalid / inadmissible (no timestamps) | docs/226 | |
| 196-203, 205, 206, 211 collectors | not assessed here | their own src docstrings and meta.json | not part of the final set; classify before any use |

## 4. Open questions for Karan
1. Which daily feature set can still be defended? Without 207 EBOCF, and with 209 flagged likewise, the defensible set is the 213 baseline + 210 + calendar + 217 (+ optionally DISBSAD as assumed).
2. Should a **prospective vintage capture** (scheduled downloads of EBOCF/system prices/DISBSAD stored with their fetch times) be started, to measure revision behaviour going forward?
3. Can Elexon supply historical EBOCF/system-price vintages (e.g. via the BSC data portal or the settlement-run files), so the D-3 vintage could be reconstructed?
4. Is a new daily holdout protocol needed? The 2025-09-28+ holdout has been seen once, so any new final claim must address that.
5. How should the NESO lag-14 boundary (9-15-day delay) be verified? Are there NESO publish timestamps?
6. Does the half-hourly target (223, also from the latest-only endpoint) remain acceptable as a secondary target given the same vintage limitation?
7. How should the retired 228 experiment be reported: omitted, or reported as a documented negative lesson on vintage leakage?