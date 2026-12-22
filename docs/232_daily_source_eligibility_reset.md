# 232: Daily source eligibility reset

Date: 15 October 2026. This note follows retirement of experiment 228. It does
not replace the frozen records. It defines what must be checked before a new
daily protocol is written.

## Decision

No daily model may be selected, refitted or scored until every input is placed
in one of the four classes below. "Available before cut-off" means available
strictly before 00:00 Europe/London at the start of delivery day D.

| class | current sources | rule |
|---|---|---|
| Allowed for a clean development feature set | Calendar variables, Elexon WINDFOR earliest issue, Elexon DGWS wind and solar, Elexon NDF demand forecast, REMIT point-in-time features | Keep the existing source-specific publication-time tests. DGWS remains conditional on the documented stratified revision audit. |
| Needs a publication-delay audit before use | NESO cost lags, DISBSAD, FUELHH fuel mix, interconnector flows, constraint breakdown, collectors 196-203, 205, 206 and 211 | Exclude until an immutable publication timestamp or retained vintage evidence supports every historical row. |
| Exclude from retrospective daily selection | EBOCF-derived cost, Elexon system prices and NIV, Elexon D-3 baselines, older daily REMIT, old NESO D-1 and D-7 lags, NESO constraint flow limits, backfilled BSUoS vintages | Do not repair these values from latest-only endpoints. |
| Prospective evidence only | Future EBOCF, DISBSAD and system-price snapshots captured before D0 | Store raw source responses and fetch times. Do not call them historical validation. |

## Minimum viable clean daily model

The first clean development candidate uses only calendar variables, the earliest
WINDFOR issue, DGWS wind and solar, and NDF demand. It intentionally contains
no realised-cost lag, latest-only Elexon market outcome or unverified NESO
publication-delay feature. Its purpose is a valid baseline for a later new
protocol, not a claim that it will outperform retired experiment 228.

## Prospective snapshot rule

`src/232_capture_elexon_d3_vintage.py` captures the D-3 EBOCF offer and bid,
DISBSAD and system-price responses. It accepts a capture only within the final
15 minutes before London D0 and refuses to overwrite a delivery-date capture.
The resulting manifest hashes every raw response. The capture proves the payload
served shortly before D0, not what Elexon served on historic dates.

## First evidence check

On 15 October 2026, the current NESO FY2026-27 Daily Balancing Costs datastore
schema was checked directly. Its records contain settlement date, settlement
period and cost components, but no publication or revision field. A current
DISBSAD response was also checked directly. It contains settlement date and
period, action identifiers, cost, volume and flags, but no publication or
revision field. Neither source can support retrospective availability claims
from its present endpoint. Both remain excluded until retained-vintage evidence
or an official archive is identified.

## Batch classification of remaining collectors

| source | classification | reason |
|---|---|---|
| DC four-day requirement forecast (197) | Allowed candidate | The stored `Forecast_Created` time is checked against the cut-off. |
| BR requirement forecast (198) | Allowed candidate | The stored forecast-production time is checked against the cut-off. |
| NESO interconnector trades (199) | Allowed candidate | The stored `Published DateTime` is checked against the cut-off. |
| School holidays (200) | Allowed candidate | Calendar dates are known in advance. |
| National Gas SAP (206) | Allowed candidate from National Gas coverage only | The first-published `Applicable At` time is retained. The ONS fallback remains separate and conservative. |
| Monthly BSUoS forecast vintages (204) | Benchmark only | Named dated files can support a benchmark after excluding known backfills. It is not a daily model input. |
| EAC auction results (196), reserve-price series (202), MID (203), N2EX (205) | Excluded | No sufficient historic publication or revision evidence for every retained row. |
| Wind BOA curtailment (201), constraint breakdown (208), FUELHH-derived variables (210 and 219), TIGGE (211) | Excluded | The required publication delay or retained forecast vintage is unverified. |
| WINDFOR earliest issue (210), DGWS (217), NDF (218), point-in-time REMIT | Allowed candidate | Existing tests check timestamp selection. DGWS remains conditional on its documented stratified revision audit. |

The focused source tests for DC, BR, interconnector trades, school holidays,
gas SAP, WINDFOR, DGWS and NDF passed on 15 October 2026. This verifies the
implemented selection rules, not predictive value.

## Candidate clean development windows

Coverage was calculated by joining complete NESO target days to the allowed
feature files. The counts are eligibility counts only.

| candidate set | complete eligible days | first to last delivery date |
|---|---:|---|
| Core: calendar, school holiday, WINDFOR, DGWS and NDF | 1,683 | 1 October 2021 to 6 October 2026 |
| Wider: core plus DC, interconnector trades and National Gas SAP | 1,510 | 22 April 2022 to 6 October 2026 |
| BR set: wider plus BR requirement forecast | 900 | 15 February 2024 to 6 October 2026 |

No feature table or model has been built from these windows yet. The next
feature-table design must pre-specify which window is used for source screening
and preserve a later unseen period for a new protocol.

## Clean development table built

`src/233_build_clean_daily_development_features.py` writes
`data/processed/clean_daily_development_features.parquet`. It contains the
allowed source columns, calendar columns and three completeness flags. It has
no realised-cost lag, EBOCF, system-price, NIV, DISBSAD or other latest-only
market-outcome feature. National Gas SAP is retained only where the retained
source label is `national_gas_first_published`; the ONS fallback is not used.

The table was built on 15 October 2026. Four dedicated table tests and fifteen
source tests passed. It remains development-only. No source-screening model,
new protocol or evaluation result exists yet.

## Required checks before a new protocol

1. Resolve the London D0 versus UTC wording discrepancy in legacy documents.
2. Audit the remaining candidate sources into the classes above.
3. Confirm historic coverage for the clean feature set.
4. Complete a development-only screen with pre-specified models and baselines.
5. Freeze a new protocol that names a later, genuinely unseen final test window.

## Explicit exclusions

This work does not rerun 228, reopen its holdout, create a performance metric,
or make an operator recommendation.
