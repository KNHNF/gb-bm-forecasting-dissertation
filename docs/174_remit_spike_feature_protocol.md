# REMIT features for the two-hour spike warning

## Fixed development feature set

The first REMIT comparison uses only the pre-existing, two-hour-cut-off state:

- capped unavailable MW;
- active notice count and active asset count;
- same-asset overlap count;
- 30-minute increase and decrease in capped unavailable MW;
- 30-minute change in active notice count.

The 100% rate of at least one active notice in 2024 means a binary notice flag
cannot discriminate spike periods. The continuous state and its change are the
meaningful first test.

## What this does not yet include

Fuel-specific outage capacity is deliberately excluded from the first test.
It needs a separate pre-specified asset-level allocation rule before it can be
used, so it cannot be introduced after inspecting model results.

The next script joins these features to the frozen 2024 DISEBSP rolling spike
target and compares the existing baseline with baseline plus REMIT. It reports
average precision, recall and false-alert count. REMIT is retained only if it
improves ranking or recall without an unacceptable false-alert increase.
