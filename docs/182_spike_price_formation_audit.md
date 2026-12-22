# Spike price-formation audit

## Purpose

This post-event audit reads Elexon's settlement bid-offer price stacks for the
fixed p95 spike cases. It identifies records included in the imbalance-price
calculation, the terminal and volume-weighted calculated stack price, System
Operator flagged-volume share, and cost concentration among the three largest
calculated records.

## Classification

- `system_action_heavy_price_stack`: at least half of final adjusted volume in
  the relevant price stack has the System Operator flag.
- `concentrated_price_stack`: the three largest adjusted-cost records account
  for at least 80% of the relevant stack's absolute calculated cost.
- `distributed_price_stack`: the stack price matches the recorded system price
  but neither rule above applies.
- `stack_price_mismatch_review`: a stored stack does not reconcile to the
  recorded price and must be inspected, not interpreted.

The relevant stack is offers when realised NIV is positive (short system), and
bids when it is negative (long system). A separate field identifies when both
sides had accepted volume.

The volume-weighted calculated stack price is reconciled to the pre-adjustment price. Elexon's
Buy Price or Sell Price may contain a published price adjustment, which is
reported separately in the audit. A difference explained by that adjustment is
not a stack mismatch.

`182_spike_price_formation_all_p95_context.csv` keeps the full original p95
case context beside the price-stack measures: target proxy cost, system prices,
NIV, accepted volumes, demand, generation mix, lags and available REMIT fields.

## Limit

The price stack says what was included in a price calculation. It does not say
why NESO selected an action, establish an outage or network constraint, or
measure official aggregate balancing cost.
