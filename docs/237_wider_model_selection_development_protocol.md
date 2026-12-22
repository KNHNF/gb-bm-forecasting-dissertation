# Wider clean-feature model-selection protocol

## Purpose

Compare the two retained models, Ridge and histogram gradient boosting, on the already saved wider-group development predictions from the frozen `234` screen. This is a development-only selection check. It does not access a final holdout, fit a model, alter a feature table, or calculate operational savings.

## Fixed evidence

- Input: `results/234_clean_daily_development_predictions.parquet`.
- Feature group: `wider` only.
- Models: Ridge and histogram gradient boosting only.
- Delivery dates: the intersection of saved wider predictions for both models.
- Error: absolute daily error against the same saved actual value.

## Analysis

The primary descriptive measure is MAE. The statistical comparison is a two-sided Diebold-Mariano test on the daily absolute-error differential, using Newey-West lag 7. There is one pre-specified comparison, so no multiple-testing adjustment is applied.

## Decision rule

Retain the model with lower matched-date MAE as the provisional clean daily candidate only if the two-sided p-value is below 0.05. Otherwise retain both. This decision is limited to the wider clean development group. A later, separately frozen protocol is required before any final evaluation.

## Guards

- Refuse input containing a delivery date from 28 September 2025 onwards.
- Refuse duplicate model-date rows or mismatched actual values.
- Record the input hash with the result.
