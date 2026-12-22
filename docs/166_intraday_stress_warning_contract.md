# Intraday stress-warning contract

## Purpose

This is a separate 1-4 hour decision-support warning. It estimates whether a
future settlement period is unusually likely to have a high balancing-cost
proxy. It does not forecast NESO dispatch, identify the cause of a balancing
action, or claim operational savings.

## Fixed first target

For a settlement period t, define a spike as a positive DISEBSP proxy cost at
or above the rolling 95th percentile of positive proxy costs in the preceding
730 delivery days. Report precision, recall, average precision and false-alert
count, alongside the base rate. Do not reuse the daily aggregate target.

## Information rule

Each feature must have an issue, revision or publication timestamp no later
than the selected intraday cut-off. The initial comparison will use a 2-hour
lead, then a separately declared 1-hour and 4-hour sensitivity if data allows.
No final physical notification, realised generation, final balancing action or
post-delivery revision may enter the feature table.

## Candidate source audit order

| Candidate family | Elexon route | Proposed feature | Gate before use |
| --- | --- | --- | --- |
| Physical notifications, MEL/MIL and PN revisions | `/balancing/physical/all` | Change in notified available output and latest pre-cut-off position | Verify revision timestamp and historic retention. |
| REMIT | `/remit/list/by-publish` and `/datasets/REMIT` | Newly published outage MW and affected fuel class | Verify message publication time, event overlap and revisions. |
| Bid-offer data | `/balancing/bid-offer/all` | Offered volume and price-side stress summaries | Verify offer submission/revision timing. |
| Accepted actions | `/balancing/acceptances/all` | Not a predictor in the first model | Retain as an explanatory outcome only unless a pre-delivery timestamp is proved. |
| Indicative market signals | `/forecast/indicated/day-ahead/history` | Directional system-stress change | Verify publication time and horizon. |

## Entry gate

Do not fit an intraday model until one settlement-period source passes all four
checks: documented schema, retrospective timestamp, enough history, and a
feature construction that uses only data available at the selected lead time.
Start with physical-notification revisions. The existing h=48 warning model is
a baseline only and must not be relabelled as intraday evidence.
