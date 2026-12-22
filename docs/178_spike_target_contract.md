# Settlement-period spike-target audit

This audit is development-only. It holds the newest 180 available delivery
dates out of the label summary, matching the protected intraday final period.

It reports four candidate labels without fitting a model:

- rolling 90th, 95th and 99th percentile of positive DISEBSP proxy cost;
- top two positive proxy-cost periods per day.

It also reports overlap with high absolute net imbalance and high accepted
balancing volume. Those are realised stress descriptors, not predictor inputs.
The audit selects a severity definition and review workload before any new
intraday feature model is trained.

## Development decision

The rolling p95 positive-cost label remains the severity target. It produced
149 labelled periods on 30 development days, so it identifies concentrated
stress episodes rather than routine high-cost periods. The top-two-positive
periods-per-day rule is retained as the fixed review workload, not as a
replacement severity label.
