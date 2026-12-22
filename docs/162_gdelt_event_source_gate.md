# GDELT exceptional-event source gate

## Question

Can GDELT news data enter the daily h=48 headline forecast or the later
settlement-period warning study?

## What the source provides

GDELT 2.0 archives 15-minute update batches from 2015 onward. Its GKG record
identifier includes the batch creation date and time. This means a historical
extract can be filtered to batches created before a stated forecast cut-off.

This does not make all articles reliably known at the instant their apparent
publication time suggests. GDELT documents that it can observe articles after
minutes or, rarely, hours. It also provides a precise article-publication
timestamp only where the source page exposes enough metadata, not for every
record.

## Decision

Do not use GDELT as a numeric feature in the daily h=48 headline model. It
would introduce too many uncontrolled choices: themes, geography, aggregation,
topic language and alert threshold. The source does not identify the specific
physical mechanism that produced a GB balancing cost.

GDELT remains eligible for a later, separate settlement-period explanation or
warning study only if all of the following are fixed before evaluation:

1. Use the GDELT batch timestamp, not inferred publication time, for the
   cut-off rule.
2. Define a small GB-relevant event dictionary before downloading a scored
   period, for example energy infrastructure disruption and severe-weather
   emergency terms.
3. Score against a settlement-period spike label, not daily aggregate cost.
4. Report precision, recall, false-alert count and lead time against a
   no-GDELT warning baseline.
5. Treat an alert as explanatory context, never as a causal dispatch claim.

## Status

This closes GDELT as a headline daily feature candidate. It does not prevent a
future intraday prototype once the separate spike-warning horizon is defined.
