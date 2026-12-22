# Historical spike-case atlas

## Purpose

The atlas is a post-event explanation record for the rolling p95 positive
DISEBSP proxy-cost label. It is separate from the forecast and warning models.
It helps identify which historical periods should receive documented case-study
research without turning after-delivery information into a predictor.

## Fixed selection rule

The full atlas contains every p95-labelled development settlement period. The
detail queue selects the highest proxy-cost p95 period for each delivery day,
then orders those day peaks by proxy cost. This avoids treating a run of periods
from one incident as many independent case studies. The first capture is the
top 20 days under this rule.

## Evidence fields

Each row retains realised imbalance, accepted bid and offer volumes, cashout
price, and available REMIT notice context. For the selected detail queue, the
tool captures Elexon market depth, accepted actions, and indicative cashflows.
These are post-event records and cannot be forecast features.

## External-context protocol

1. Start with Tier A official Elexon or NESO records.
2. Use Tier B public bodies, such as the Met Office, Ofgem, NESO notices or a
   directly relevant incident report, for conditions outside the market data.
3. Use Tier C credible contemporary news only as context, with a URL, publisher,
   publication time and a statement of what the source does and does not show.
4. Do not assign causality to an operator, asset, city, weather event, football
   match, or geopolitical event unless a dated source directly supports it.
5. Record "unexplained from public evidence" when the evidence does not support
   a claim. That is an acceptable result.

## Limits

`approx_cost_gbp` is a project proxy, not official aggregate NESO balancing
cost. Indicative BMU cashflows are neither NESO total cost nor a company-level
causal measure. The atlas reports observed context, not counterfactual savings,
dispatch reconstruction or a voltage diagnosis.
