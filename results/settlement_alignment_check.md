# Settlement period alignment check

Run on 29 to 30 September 2026 with `scripts/check_settlement_alignment.py --days 730` (679 test days, 30 June 2024 to 29 June 2026, h=48 XGBoost, same settings as `06_xgboost_model.py`).

## The issue

The raw `demand_outturn` and `generation_mix` files number half-hours from 00:00 UTC. System prices use official settlement periods, where period 1 starts at local midnight (23:00 UTC the day before in British Summer Time). Merged on (date, period), demand and generation mix are two periods behind the price rows for about seven months a year. Confirmed against the live Elexon API on 1 July 2026 (period 1 starts 23:00 UTC the day before) and 29 March 2026 (46 periods), and against your own data: solar share peaks at period 25 in both summer and winter, which is UTC-based.

## What was compared

The raw demand and generation-mix files were re-keyed to official periods, the feature table was rebuilt in memory with the functions in `04_build_features.py`, and the h=48 XGBoost was fitted on both versions over the same days. At h=48 only `demand_mw_lag48` and `wind_mw_lag48` use these files (2 of 12 features). Nothing in `data/processed` was changed.

## Result

- 60.7% of feature rows have a different `demand_mw` value after re-keying.
- 32,447 test periods scored on both versions.

| | MAE (GBP per period) | RMSE (GBP per period) |
|---|---|---|
| Original keys | 98,700 | 139,984 |
| Official periods | 98,686 | 139,881 |

- MAE differs by 14 GBP (0.014%) and RMSE by 103 GBP (0.07%).
- The two sets of forecasts differ by 13,426 GBP per period on average, but the differences do not change accuracy.

## What it means

The misalignment does not change the headline accuracy at h=48, so I have not re-run the pipeline or changed any reported number. It is a data-handling defect that should be stated in the report (data section or limitations) and fixed in any future run. In British Summer Time the `_lag48` demand and wind features are actually 23 hours old rather than 24, which is a small breach of the 24-hour information rule for those periods. This was checked for h=48 only, not h=1, and only with XGBoost.

## Fix

`gb-bm-data` 0.2.0 returns official periods from `get_demand_outturn` and `get_generation_mix` (`utc_index=True` gives the old numbering). The raw files in this repo were fetched with the old logic and are unchanged.
