# h=48 data-availability contract

## Headline task

The headline h=48 task forecasts all 48 half-hour settlement periods of delivery
day D before D begins. It is a day-ahead forecast, not a two-calendar-day-ahead
forecast.

## Admission rule

For a date-level source, retain a value for delivery day D only when its recorded
publication date is no later than D-1. For a timestamped source, retain it only
when its issue time is before 00:00 UTC at the start of D. A source with only a
delivery date and no issue or publication date cannot enter historic selection.

For a settlement-period source, the equivalent rule is that every value used for
day D must have been available before 00:00 UTC at the start of D. The h=48 name
comes from 48 settlement periods, not from a 48-hour lead time.

## Consequences for previous source screens

The 2024 daily-context collector and the source audits numbered 149, 151 and 154
used D-2. They are conservative source screens, not proof that a source fails the
headline day-ahead rule. Their rejections must be revisited only where the source
has a documented timestamp and a credible D-1 path. Do not reuse the D-2 context
test as a headline comparison.

The existing headline feature code already applies the right concept: at h=48 it
excludes same-day lags and permits information known before delivery day D. See
`src/05_lear_baseline.py` and `src/06_xgboost_model.py`.
