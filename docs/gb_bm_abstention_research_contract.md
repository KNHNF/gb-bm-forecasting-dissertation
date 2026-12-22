# GB BM forecast abstention study: research contract

## Scope

This study asks whether a forecast-time uncertainty rule can identify h=48 GB
Balancing Mechanism cost forecasts that should be withheld. The target remains
the existing aggregate-cost proxy. It is a forecasting and risk-support study,
not an executable trading strategy.

## Frozen forecast-time rule

Every h=48 prediction is treated as issued before the delivery day starts in
Europe/London time. A feature is permitted only when it is either deterministic
calendar information or a realised value at least 48 settlement periods old.
External forecast inputs require a source-level vintage audit showing their
publication timestamp falls before that cutoff.

`src/101_feature_availability_manifest.py` audits the feature-selection rule.
It supplements, but does not replace, existing source audits such as
`src/56_build_fou2t14d_london_availability.py`.

## Question and comparison

Primary question: can an abstention policy reduce error in the forecasts it
retains without hiding poor performance through excessive withholding?

The later evaluation will compare an always-forecast baseline with pre-defined
uncertainty policies on the same rolling out-of-sample dates. It will report
coverage, per-settlement-period MAE and RMSE, daily aggregate MAE and RMSE,
interval coverage, interval width and worst-decile error. Results will be
broken down by the existing volatility and cost-regime definitions.

## Pre-registered controls

- The rolling calibration window, h=48 horizon and target transformation stay
  aligned with the existing model evaluation.
- No policy threshold may be selected using the final evaluation period.
- A shuffled-residual placebo must be reported beside any apparent gain.
- A policy that improves covered-period MAE only by withholding most forecasts
  is not treated as useful.
- No result may be presented as live execution performance or tradable P&L.

## Completion evidence for later batches

The uncertainty-model batch is complete only when it writes reproducible
predictions and interval outputs for every common test date. The abstention
batch is complete only when it writes the common-date comparison table and the
placebo result, including a clear failure statement if the policy does not
improve the stated measures.
