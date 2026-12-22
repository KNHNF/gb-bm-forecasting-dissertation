# 268: Vintage-leakage diff plan (draft, 17 October 2026)

## Question
Do the development features equal what would have been available live? For each source, rebuild the feature for a recently captured delivery day D with the development code path, at least two days after D, and compare it with the value captured live before the London D0 cut-off.

## Why
Development features were built from stored historical files. If a source returns only the latest version, was revised after first publication, or uses a different availability rule, the development table contains information that was not available at forecast time. The live write-once captures are the only ground truth for this; any difference measures vintage leakage in the development set.

## Sources and expected outcome
| Source | Live capture | Historical rebuild | Known risk |
|---|---|---|---|
| WINDFOR earliest | src/252 (single 00:00 UTC point, date query) | src/210 clean_wind | none expected; same query |
| DGWS | src/248 | src/217 fetch_one + features | edge periods; endpoint may return the latest issue only |
| NDF | src/248 | src/218 fetch_one + features | last pre-cut-off issue only; early capture would differ |
| DC four-day | src/255 | src/197 asof_features | development used a conservative next-day availability rule; live uses observed capture time |
| Interconnector trades | src/257 | src/199 asof_features | timezone of Published DateTime unverified; BST test pending |
| National Gas SAP | src/256 | src/206 asof_features | retained vintages only cover a rolling window |
| School holidays | src/258 | src/200 national_share | calendar, deterministic |

## Method
1. Live days available: 2026-10-18 first (capture 17 October). Add each later delivery day. Do not diff a day until D+2 so the historical endpoint has settled.
2. Script (to write when two or more live days exist, planned src/269): for each live manifest, rebuild the feature with the development function for the same D, compare to the manifest value and availability time, write a write-once CSV with columns source, D, live_value, rebuilt_value, abs_diff, rel_diff, live_available_at_utc, rebuilt_available_at_utc.
3. Tolerances: identical (relative difference below 1e-9) is a pass; any other difference is reported, not hidden.
4. Impact: for any source that differs, replace the development feature by the live-style value on the live days, refit nothing, and report the change in the Ridge forecast (GBP and as a share of the forecast). If more than one source differs systematically, state the development evidence as potentially optimistic by that amount.
5. Cadence: weekly until 30 live days exist, then monthly. Report the number of days compared per source.

## Related checks done today (17 October 2026)
- Embargo versus NESO publication lag: three snapshots of the NESO daily cost feed (2026-09-16, 2026-10-14, 2026-10-17) show the latest published day lagging the snapshot date by 7, 8 and 6 days. The 15-day embargo is conservative against these observations, but historical lag is unobserved (no publication timestamps exist for older rows). src/267 now polls the feed and logs first-seen dates; run daily.
- Revisions: between 2026-09-16 and 2026-10-14 the overlapping 147,914 settlement periods changed in 10 rows by rounding noise only; between 2026-10-14 and 2026-10-17, 29 rows changed by at most GBP 0.6 and no daily total moved by more than 3e-8 in relative terms. No material revision is observed over at most one month. Older settlement-run revisions are not ruled out.
- Imputation and scaling: the only imputer and scaler are inside sklearn pipelines fitted on the training window (src/234, 244, 263, 265). No interpolation, back-fill or centred rolling statistic exists in the clean pipeline (grep).
- Clock-change days: the target keeps 46- and 50-period days. In the nested development results there are 4 days with 46 periods (mean absolute error GBP 3.38m) and 2 with 50 periods (GBP 1.68m) among 779; too few to conclude. Flag them in the report; the primary prospective score includes 25 October 2026 (50 periods).
