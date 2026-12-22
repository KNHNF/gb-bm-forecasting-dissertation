# Live trial start audit

## Capture attempt

On 14 October 2026 at 09:24 UTC, the prospective context collector ran for
delivery day 15 October 2026. This was later found to be before the correct
contractual cut-off of 15 October 2026 at 00:00 UTC. The retained manifest is
`data/raw/prospective_snapshots/live_context_2026-10-15_20261014T092436Z.manifest.json`.

## Result

| Source | Records selected before cut-off | Status |
|---|---:|---|
| Elexon daily demand | 1 | Available |
| NESO daily OPMR | 1 | Available |
| NESO operational wind | 0 under invalid preliminary rule | Reassess with corrected cut-off |
| Elexon daily margin | 0 under invalid preliminary rule | Reassess with corrected cut-off |

The wind endpoint had 48 records for the delivery day, issued at 08:52:59 UTC
on 14 October. That timestamp is before the correct h=48 cut-off and is
admissible. It was omitted only because the preliminary collector used the
wrong D-1-midnight rule. The Elexon daily-margin response had no record for
the delivery date. The bundle validator correctly rejected the preliminary
manifest under its then-current rule.

## Decision

Do not use the preliminary manifest as trial evidence. Re-run the corrected
collector at or after 00:00 UTC on 15 October, then validate the resulting
bundle. Retain the preliminary payloads only as an audit record of the
implementation correction.

The next data task is to validate the corrected live capture and determine
whether margin is required for the frozen daily model or only optional context.

## Corrected required availability input

The frozen daily model does not require the Elexon daily-margin feed. It does
require total generation availability. A direct live probe of Elexon
FOU2T14D returned 2,717 records for 15 October, including records issued at
22:00 UTC on 13 October. The collector now retains the latest record per fuel
or interconnector category before the correct cut-off and sums `outputUsable`.
