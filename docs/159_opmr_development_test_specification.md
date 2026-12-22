# OPMR development-only value test

## Decision before fitting

This is a single incremental-value test for NESO's daily Operating Margin
and Plant Reserve (OPMR) publication. It does not alter the frozen headline
holdout and it does not test optional `Negative Reserve`.

## Eligible information

- Delivery horizon: all 48 settlement periods of delivery day D, predicted
  before day D begins.
- Revision rule: for each delivery date, select the latest OPMR record with a
  `Publish Date` no later than D-1.
- OPMR coverage used for scoring: 1 January 2024 to 31 December 2024.
- Training and scoring records must fall before the fixed final daily holdout.

## Fixed comparison

The unchanged daily XGBoost feature set is the baseline. The candidate adds
only the following six OPMR fields:

1. `Peak Demand Forecast`
2. `Generator Availability`
3. `Generation Availability Margin`
4. `OPMR total`
5. `National Surplus `
6. `Minimum Demand Forecast`

The rolling calibration window is 180 days. Evaluation begins only after the
first 180 matched OPMR days. XGBoost parameters are imported unchanged from
`src/19_neso_daily_models.py`.

## Decision rule

Retain OPMR for an independent development-period confirmation only if it
reduces MAE relative to the baseline and its one-sided directional
Diebold-Mariano comparison is significant at the pre-stated 5% threshold.
Otherwise close OPMR as a tested but non-retained day-ahead source. This test
does not claim operating savings or recreate dispatch.
