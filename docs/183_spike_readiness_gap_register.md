# Spike-study readiness gap register

## What the completed data shows

The p95 set has 149 periods on 30 delivery days. A median event day contains
3.5 labelled periods and the largest contains 15, so research should use spike
episodes rather than treating every labelled period as a separate incident.

The most expensive proxy-cost days are not simply the highest cashout-price
days. For example, 11 and 12 April 2023 have large proxy-cost episodes with
prices around GBP 138 to GBP 140/MWh. Price-stack evidence therefore needs to
be read with accepted volume and imbalance, not alone.

All 149 p95 periods have accepted volume on both sides. A short or long system
direction is useful, but it is not a complete account of balancing activity.

## Remaining gaps and closure path

| Priority | Gap | Why it matters | Closure path | Status |
|---|---|---|---|---|
| 1 | Detailed action ledger coverage | The full-price-stack audit shows price formation, and all p95 periods now also have acceptance and indicative-cashflow payloads | Immutable collection completed for all 149 periods. Build an episode-level summary next, rather than repeating collection | Closed on 15 October |
| 2 | No episode definition | Consecutive periods on one incident should not be researched or counted independently | Group adjacent p95 periods, with a documented same-day continuity rule, then produce one episode table and select a representative period | Open |
| 3 | External operational context is sparse | Public price data does not establish a physical reason for an action | Research 30 episodes through NESO/Elexon reports, REMIT, weather and only then dated credible news. Preserve unresolved cases | First four cases started |
| 4 | The settlement-period target is a proxy cost | It is not official NESO aggregate balancing cost | Keep it labelled as a DISEBSP proxy. Use official NESO cost only for the separate daily h=48 forecast | Structural limit, controlled |
| 5 | No timestamp-valid historic intraday feature set | Retrospective bid-offer, PN and system-warning data lack the required historic publication record | Run a local watcher that saves immutable BOD, PN and system-warning snapshots before delivery. Build a warning model only after enough prospective history exists | Open |
| 6 | Spike warnings remain weak | Rarity is extreme and REMIT failed the development retention rule | Retain the calendar baseline only. Do not add a new model until a source passes timestamp, coverage and development-value gates | Controlled negative result |
| 7 | No valid prospective daily forecast yet | The h=48 trial needs a source bundle available before the delivery cut-off | Repair live source scheduling and save one frozen context-only forecast, then wait for the delayed official outcome | Open |
| 8 | Historic weather forecast vintages are missing | Observed weather after delivery is useful for explanation but invalid for h=48 prediction | Obtain a documented forecast-vintage archive, audit issue time and coverage, then test once on development data | Open |

## Decision rule

The next technical item must close a named gap. Do not add another model merely
because it is available. Post-event evidence improves explanation. Only features
with a verified pre-delivery timestamp can improve the warning model.
