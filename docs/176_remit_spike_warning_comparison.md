# REMIT spike-warning comparison

The REMIT study is separate from the h=48 daily-cost forecast. It predicts a
settlement-period high-cost warning two hours before delivery.

The target is positive DISEBSP proxy cost at or above the preceding 730-day
95th percentile. Each validation day is trained only on the preceding 730
delivery days. The newest 180 matched days are reserved and are not used in
the development comparison.

The comparator is a calendar-only XGBoost warning. The second model changes
only by adding the two-hour-cut-off REMIT feature set. A seasonal
settlement-period rate is reported as an additional simple benchmark.

Every method issues exactly two alerts per delivery day. The decision rule is
to retain REMIT only if it improves average precision or two-alert recall
without an unacceptable increase in false alerts. No result implies saved
NESO balancing cost or recreated dispatch.

## Development result

On the pre-specified 180-day development window, calendar-only average
precision was 0.0377 and it detected 3 of 15 realised spikes under the
two-alert-per-day workload. Calendar plus REMIT average precision was 0.0053
and it detected 2 of 15 spikes, with 358 false alerts rather than 357.

REMIT is therefore rejected as an input to this first warning model. The final
180-day holdout was not run and remains protected.
