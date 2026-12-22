# 234: Clean daily development-screen protocol

Date: 15 October 2026. This protocol applies only to the source-gated table
created by `src/233_build_clean_daily_development_features.py`.

## Boundary

The screen uses delivery dates no later than 27 September 2025. Dates from 28
September 2025 onwards are exposed by retired experiment 228 and are blocked.
The screen is not a final evaluation and cannot produce a final performance
claim.

## Target and information rule

The target is `neso_daily_cost_gbp`. Each forecast uses only its named feature
group. Training labels must have dates no later than 15 calendar days before
the first date in each forecast block. This is a conservative outcome-publication
embargo, not evidence that all historical NESO target publications took exactly
15 days.

## Source groups

| group | columns | availability flag |
|---|---|---|
| Calendar | `day_of_week`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos` | all complete-target rows |
| Core | Calendar plus school holiday, earliest WINDFOR, DGWS solar/wind and NDF demand | `is_core_complete` |
| Wider | Core plus DC four-day requirement, timestamped interconnector trades and National Gas SAP | `is_wider_complete` |
| BR | Wider plus BR requirement forecast | `is_br_complete` |

The table already excludes realised-cost lags, EBOCF, DISBSAD, system prices,
NIV and other latest-only market outcomes. The implementation rejects their
column names again as a defence in depth check.

## Models

For every eligible group, fit the following pre-specified arms:

1. `calendar_mean`: training-set mean by day of week and calendar month, with
   the training-set global mean as fallback.
2. `ridge`: median imputation, standardisation and `RidgeCV` over a fixed
   alpha grid from 0.01 to 10,000.
3. `hist_gradient_boosting`: median imputation followed by
   `HistGradientBoostingRegressor` with fixed hyperparameters.

The BR arm is a coverage-limited source test. It is not sufficient on its own
to choose a final model.

## Rolling development screen

- First block starts after 365 eligible training days within the selected group.
- Training expands from the first eligible group date to the embargo boundary.
- Refit every 30 calendar days.
- Score eligible dates in each next 30-day block.
- Save one prediction row per arm and delivery date. Never overwrite an
  existing screen output.

## Required outputs

The screen writes saved predictions, a run manifest and a refit log under the
`234_` prefix. Batch 3 will calculate matched-sample MAE, RMSE and
Diebold-Mariano tests from those saved predictions. It will apply Holm
correction inside each pre-specified source-group comparison family.

## Constraints

This protocol does not reopen experiment 228, choose a new final test period,
or imply deployment readiness. Any amendment after the first screen run must
use a separate addendum and new run identifier.
