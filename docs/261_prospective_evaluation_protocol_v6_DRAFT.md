# 261: Prospective daily evaluation protocol (v6, frozen 25 October 2026)

Drafted 17 October 2026; revised 18 October 2026 after external review rounds 2 and 3, and 25 October 2026 after round 4 (report/drafts/review_log.md). Supersedes docs/261_prospective_evaluation_protocol_DRAFT.md (v5, SHA-256 26d11a6ffc98e8b0fa576773ea65e4d82e002bf4b696f328913ff17cc8ba080d). This file keeps its original name (`_v6_DRAFT.md`) so that paths recorded before the freeze stay valid; its frozen status is set by this heading, the tag `protocol-261-v6-frozen` and the freeze record.

## 0. Freeze record and deviations before the freeze

The protocol becomes binding only when frozen. The freeze record in DISSERTATION_STATUS.md contains:
- the SHA-256 of this file as frozen;
- the freeze commit and an annotated tag (`protocol-261-v6-frozen`), pushed to the remote;
- the freeze time in UTC;
- a manifest of every forecast file existing at the freeze (delivery date, machine, path, SHA-256);
- the tail of data/raw/neso_daily_balancing_costs/polls/polls_log.csv at the freeze;
- the CKAN `last_modified` of the 2026-27 daily cost resource at the freeze, read with `resource_show` (metadata only);
- the pip freeze hash and the `numpy.show_config()` hash of each machine;
- the email to the supervisor or module leader carrying the protocol hash and the manifest hash, sent before the next poll.

Claim made by the freeze: the protocol was frozen before the author retrieved any outcome for a sample day. The original v5 aim (freeze before the first outcome is published) was not met; see deviation D2.

The freeze time and freeze commit cannot be written inside the file they fingerprint; they are recorded in report/freeze/261_freeze_record_FINAL.md, in the annotated tag `protocol-261-v6-frozen` and in DISSERTATION_STATUS.md. Last poll before the freeze: 2026-10-24 13:07 UTC, latest settlement date 2026-10-11, file hash fd18f4a8... (unchanged in every poll from 19 to 24 October).

Deviations recorded before the freeze:
- D1 (18 Oct): interconnector trades captured earlier than planned for delivery 18 Oct (rehearsal day). Logged, not a fallback trigger.
- D2 (25 Oct): NESO published settlement dates 2026-10-12 to 2026-10-21 in one update; CKAN `last_modified` 2026-10-25 08:05:36 UTC. This was before the freeze, so the outcome for 21 October (the first sample day) and for rehearsal days 18 and 19 October were public while the protocol was unfrozen. The author's last retrieval before the freeze was the 24 Oct 13:07 UTC poll, which showed 11 October.
- D3 (25 Oct): an external reviewer's API check at about 08:35 UTC on 25 Oct returned one half-hour record (settlement period 1) for 21 October while confirming the feed had updated. No daily total was computed, and no value was shown to the author. The reviewer also counted settlement periods per date (48 each for 18 to 21 October) without reading values.
- D4: delivery 20 Oct has no forecast (laptop shut down before the cut-off). Not backfilled. It falls before the sample start (section 2).
- D5: deliveries 22 and 23 Oct exist only from the server and have no external timestamp before the cut-off. Their result files were committed to the repository on 24 Oct at 13:03 UTC (commit b9cf4f5), before NESO published their outcomes.
- D7: the raw source payloads for 22 and 23 Oct are on the server only; the repository copy holds 4 of the 6 manifests for 22 Oct, so src/269 fails there. Copy the server's payload folders into the repository (or save the server's src/269 output with its hash) as soon as possible after the freeze, and record the date and which was done. Until then, 22 and 23 Oct are verified on the server only.
- D9: when 22 and 23 Oct were captured, the laptop was the official machine and the server ran as a no-push shadow, and DISSERTATION_STATUS.md (22 Oct) recorded 22 Oct as an official missed day. The machine rule in section 6 makes the server's file official for every date, which reclassifies 22 and 23 Oct as scored days. This change was made on 25 Oct, before NESO published any outcome for 22 or 23 Oct (the feed ended at 21 Oct), and it does not depend on any forecast or outcome value.
- D10: the server's baseline files for 22 and 23 Oct record pip_freeze_sha256 e3b0c442..., the SHA-256 of an empty string: `pip freeze` returned no output on the server and src/271 recorded the empty result without an error. The server environment for those days is therefore not hashed. As soon as possible after the freeze, record the server's `pip freeze` output and hash (labelled as recorded after capture, with its date), fix the server venv so pip freeze works, and make src/271 fail or flag when the output is empty (a dated code change affecting future days only).
- D8: delivery 19 Oct was captured with earlier versions of src/255 and src/271 (commit 9017585); it is a rehearsal day under the sample start rule (section 2).
- D6: at the freeze the 23:15 London safety run is not built and the server has no RFC 3161 timestamp step. The laptop pushes each day's result files to the private remote shortly before the cut-off; the server does not push.

## 1. Purpose and claims
Collect and score day-ahead forecasts of the official NESO daily balancing cost that were saved before delivery. The result is prospective evidence: not an operator instruction, not a dispatch model, not a claim of savings. Development (to 27 September 2025), sensitivity and prospective results are reported separately and labelled. Proxies (Elexon EBOCF and DISBSAD, NESO BSUoS forecasts) appear only as baselines, never as headline evidence. The retired experiments 227 to 231 are mentioned only as a withdrawn result.

## 2. Boundary and sample
- Sample start rule: the hypothesis sample starts at the first delivery date whose per-script SHA-256 values for src/244 to 258 and src/271 (recorded by src/271) equal those of the frozen commit. This rule uses provenance only and was fixed before any outcome for a sample day was retrieved. It gives 2026-10-21: the forecasts for 21 to 25 October share identical script hashes, and no file in src/24x, src/25x or src/271 has changed since commit e2286ce.
- 2026-10-18 is a rehearsal day: its forecast file has no live baselines, no code, model or environment hashes and no independent timestamp.
- 2026-10-19 is a rehearsal day: it passes src/269, but it was captured at commit 9017585 with earlier versions of src/255 (DC adapter, before the history-CSV fallback) and src/271; src/244 is unchanged.
- 2026-10-20 is a missed rehearsal day: no forecast was saved before the cut-off (laptop shut down). Never backfilled.
- Every delivery day from 18 October appears in a flow table: rehearsal, missed (with cause), fallback, or scored. Rehearsal-day errors are reported in an appendix, labelled rehearsal, whatever their values. A sample day with no forecast file before the cut-off is a missed sample day: counted, cause recorded, never backfilled.
- Each forecast is created before 00:00 Europe/London on its delivery date D and uses only sources published before that instant (docs/250, src/244 to 258, 271).
- The exposed period (28 Sep 2025 to 17 Oct 2026) is never scored. Training on it is allowed: prospective validity depends only on the model being frozen before outcomes exist. Decisions taken after experiments 227 to 231 were informed by that period; list them in the report.

## 3. Arms
Scored candidate: fixed Ridge (wider features) at the frozen commit, refit daily on labels at least 15 days old (RidgeCV chooses alpha at each fit). Nested selection results (section 7b) are the development estimate for it and are conservative by 2.7%. The live pipeline refits daily whereas the development screen refit every 30 days; the effect is unquantified and stated as a limitation. Training uses every complete settlement date present in the feed snapshot captured before D0 and at least 15 days old; if the feed is stale, the training window stops growing for every arm alike.

| Arm | Definition | Role |
|---|---|---|
| Ridge (wider) | as above | candidate, primary |
| HGB (wider) | as docs/234, daily refit | secondary, reported beside Ridge, never headlined |
| B1 | weekday-month mean of the training window | baseline, and the fallback arm |
| B2 | mean of the 7 most recent complete settlement dates (section 6) present in the NESO daily-cost feed captured live before D0 (src/271 saves the feed and its hash); the development proxy uses an 8-day lag | secondary baseline |
| B3 | Ridge on WINDFOR, DGWS wind and NDF demand only | baseline, H3 |
| B4 | official cost regressed on the Elexon EBOCF+DISBSAD proxy for settlement day D-3, captured live (fixed D-3 lag; training pairs on the Ridge schedule) | baseline, H2 |
| B4c | B4 plus weekday terms | secondary baseline |
| B6 | equal-weight mean of B1 and B4 | baseline, H1 |
| B5 | NESO monthly BSUoS forecast spread to days; latest vintage uploaded before D0; availability is the CKAN upload time (an upload time, not an independently verified publication date); uncalibrated and scope differs (it over-forecasts by GBP 1.49m a day in development) | secondary descriptive comparison only |

B2 age: for every forecast, record the age of B2 in days (D minus the latest settlement date used). src/271 writes it from the forecast date onwards; for earlier sample days it is computed from the saved, hashed feed snapshot. B2 is reported by age. Publication is bursty (no new date between 12 and 25 October, then ten dates at once), so B2's age varies from about 4 to 14 days.

HGB versus Ridge is not a prospective selection question: a 3% MAE gap cannot be separated at any available sample size.

## 4. Primary hypotheses (fixed-sequence, one-sided, 5% each)
Each is tested only if the previous one rejects (references to verify: Westfall and Krishen, 2001; Maurer, Hothorn and Lehmacher, 1995).
- H1: Ridge beats B6.
- H2: Ridge beats B4.
- H3: Ridge beats B3.

H1 was chosen over B2 by this rule, written before any prospective outcome: use the most demanding benchmark whose simulated power at n = 34 is at least that of the alternative. B6 has lower development MAE than B2 at the live lag (4.04m against 4.37m) and power 0.55 against 0.43 (results/272). B1 and B2 differ by 0.4% at a 15-day lag and 7% at an 8-day lag. Feed lag affects B2 only, so it cannot change H1.

Metric: absolute error in GBP per day. Primary test: fixed-b Diebold-Mariano, Bartlett kernel, b = 1.0, one-sided, critical value 3.77 for every comparison, development and prospective (mean of 20 simulations of 10,000 paths, standard deviation across chunks 0.07, results/272). Reason: it is the least oversized of the tests tried, with simulated null sizes of 0.03 to 0.10 at n = 34 (results/264), against 0.08 to 0.22 for DM-HLN and 0.06 to 0.16 for Newey-West. It is conservative: on 779 development days it narrowly missed B4 while the interval for the MAE ratio excluded 1. Secondary: fixed-b with b = 0.25 (critical value 2.18) and a block-bootstrap interval for the MAE ratio. DM-HLN and Newey-West DM are reported descriptively and flagged as not size-controlled. No sign or Wilcoxon test. Scaled-error and log-ratio losses gave no power gain, so absolute error stays. References to verify: Diebold and Mariano (1995); Harvey, Leybourne and Newbold (1997); Kiefer, Vogelsang and Bunzel (2000) for the b = 1 Bartlett case and its tabulated critical value (check against 3.77); Kiefer and Vogelsang (2005); Coroneo and Iacone (2020).

## 5. Secondary analyses (fixed table, reported in full)
1. HGB, B2, B4c, B5 and shadow arms against the same benchmarks, with intervals, no tests.
2. MAE and rMAE with and without the three largest-loss days.
3. RMSE, signed error (bias) and high-cost days (top decile of training-window costs).
4. Overshoot and undershoot, descriptive only, for every arm: the count of over-forecast and under-forecast days and the mean size of each. A Murphy diagram (elementary quantile scores over all levels in (0, 1)) for Ridge, HGB, B4 and B6, showing whether one arm dominates under every asymmetric linear loss (reference to verify: Ehm, Gneiting, Jordan and Krüger, 2016). No asymmetric loss with a chosen weight or linex parameter is tested or headlined.
5. Prediction intervals are NOT part of this protocol: coverage cannot be verified tightly with about 40 days. They remain a development-only extension and a possible later pre-declared arm.
6. Clock-change days (25 October 2026 has 50 periods) are included in the primary score and also shown separately.
7. B2 by age (section 3).

## 6. Scoring rules
- Outcome: the official NESO daily cost as first published. A settlement date is complete when the feed holds the expected number of settlement periods for that date (46, 48 or 50). Its outcome is first-published at the first poll of src/267 at which the date is complete; record that poll's file hash and the resource's CKAN `last_modified`. Later revisions are logged and reported as a sensitivity against the latest vintage. Revision practice is unverified beyond a few snapshots with negligible changes; keep polling.
- A day is scored only if its official forecast file and snapshot exist, hashes match, and the forecast was created before the cut-off (src/246 and the verifier src/269 enforce this).
- Official file when two machines ran: for each delivery date the official file is the server's (OVH VPS, Ubuntu 24.04, cron) if it passes src/269, otherwise the laptop's (Windows, Task Scheduler). Both files are retained. Both machines run the same commit and Python 3.11.13; the laptop's pip freeze hash is c579c7d9 (days 19, 21, 24 and 25 Oct), and the server's was not recorded for 22 and 23 Oct (deviation D10). Files agree to a relative tolerance of 1e-9 (observed: Ridge about 1e-13 relative, HGB identical, baselines about 1e-13); a difference above that tolerance is a deviation and is reported. The choice never depends on forecast values. This rule was fixed at the freeze and applies to every date from the sample start.
- External timestamps: the laptop pushes each day's result files to the private remote; the remote's push log is the external evidence for those days. From the first delivery day after the step is committed and tested, the server obtains an RFC 3161 timestamp for each manifest hash immediately after saving and before the cut-off (authority to verify; FreeTSA is a candidate). Days before that are listed with the evidence each one has.
- Source payloads: a payload that the adapter accepted before the cut-off is valid for scoring. Later audits of a source (for example interconnector trade counts of 0, or DC values taken from the history CSV) are reported and never used to re-score a day. The interconnector adapter refuses an empty payload; a count of 0 means a non-empty payload with no admissible D-1 trades. The DC adapter's history-CSV fallback parses the DD/MM/YYYY and ISO date formats explicitly and is covered by a test.
- Missing data: if any required input for an arm is missing at the cut-off, that arm's scored forecast is B1 (flagged fallback); if B1 itself fails, use the training-window mean. Captures made earlier or later than planned but before the cut-off are logged, not fallback triggers. Report realised cost on fallback days against other days. A day with no forecast file before the cut-off is a missed day: excluded, counted, cause recorded, never backfilled.
- Timing: one planned run at 23:49 London (the last NDF issue before the cut-off appears at about 23:47) with the forecast saved within about five minutes. If a 23:15 London safety run exists, the last complete file saved before the cut-off is scored.
- One scored forecast per day per arm. A forecast is never edited, re-run or replaced after delivery. Every version is retained and logged. Model code, features and hyperparameters are frozen at the freeze commit; any change is a dated deviation affecting future days only. If BLAS thread counts are pinned, that is done before the freeze and recorded.
- Clock change: the cut-off for delivery 25 Oct was 23:00 UTC on 24 Oct; from 26 Oct it is 00:00 UTC. scripts/run_daily_chain.py waits until 23:49 Europe/London internally; no scheduler or service timeout may stop it during that wait.

## 7. Sample size, looks and power
Nested development power (src/270, src/272; fixed-b b = 1.0; block 14; all seasons; "kept" is the share of the development gain assumed to survive, by shifting):

| Hypothesis (nested gain) | gain kept | n = 34 | n = 48 | n = 90 | n = 365 |
|---|---|---|---|---|---|
| H1 vs B6 (32.9%) | 100% | 0.55 | 0.60 | 0.72 | |
| | 50% | 0.25 | 0.29 | 0.36 | |
| H2 vs B4 (27.3%) | 100% | 0.39 | | 0.51 | 0.86 |
| | 50% | 0.20 | | 0.25 | 0.46 |
| H3 vs B3 (14.4%) | 100% | 0.21 | | 0.27 | 0.51 |
| | 50% | 0.13 | | 0.13 | 0.23 |

All figures are upper bounds: development gains are not free of selection (the candidate set and block design were mine), and B4 and B6 are flattered by revised EBOCF in development. The simulated null size of the test is 0.07 at n = 34.

Looks:
1. Capture health only (counts, hash checks, missing days, feed completeness). No error peeks.
2. Dissertation cut: delivery dates 2026-10-21 (sample start, section 2) to 2026-11-27, 38 days before any missed days. The analysis runs on the first daily poll on or after 2026-12-05 at which every sample date is present and complete, and no later than 2026-12-14. Dates still not complete at 2026-12-14 are listed and excluded. The formal test runs at any n of 10 or more; below 10 the result is descriptive only. This is the first and only formal test for the dissertation.
3. Paper sample: only delivery dates 2026-11-28 to 2027-04-30 (about 150 days), an independent replication tested at 5%, with the same completeness rule and an analysis date no later than 2027-05-31. The pooled result is descriptive only. No alpha spending is needed because the samples do not overlap.
The scoring and analysis script is frozen at the same commit and run once per look.

## 7b. Nested development evidence (src/265, src/266; results/265, results/266)
Configuration choice was re-made at every refit from labels at least 15 days old. On 779 matched days (to 27 Sep 2025): nested MAE GBP 2.707m against fixed Ridge 2.636m and fixed HGB 2.555m (selection flattered the fixed arms by 2.7% to 6.0%). Nested MAE ratio against B2 0.580 (block-bootstrap 95% interval 0.51 to 0.67), B4 0.727 (0.66 to 0.84), B3 0.856 (0.76 to 0.95), B6 0.671 (0.61 to 0.75), NESO B5 0.627 (0.55 to 0.71). Fixed-b (b = 1.0) rejects against B2, B1, B6, B3 and B5; against B4 it narrowly does not (t 3.63), while b = 0.25 does (t 2.97). A wider-feature configuration was chosen in 24 of 28 blocks. These are development results.

## 8. Shadow arms (descriptive only, declared now)
At most four, never tested, never able to trigger fallback for the primary, same capture, cut-off, file and commit as the primary:
- S1: mean of Ridge and HGB.
- S2: the nested selector, run automatically at each refit.
- S3: Ridge with the lagged official 7-day mean added as a feature at the true lag.
- S4: HGB quantiles (q10, q50, q90), with a binomial interval on exceedance, no coverage claim.

No arm is added or removed after the freeze; a new arm needs a new protocol with its own start date. An arm starts on the first delivery day after its runner is committed and tested; earlier days are reported as not run. A shadow arm can only become a hypothesis in a later protocol tested on later days, never in the same sample.

## 9. What a null result means, and what is claimed
Wording template: "With n scored days the primary test did not reject (one-sided p = x). The block-bootstrap 95% interval for the MAE ratio was [a, b], compatible with gains up to (1 - a)% and losses up to (b - 1)%. At this n the test had about y power to detect the shrunk development gain of z%, so the study cannot distinguish no gain from a gain of that size." Never write "comparable", "no improvement" or "the model does not work".

Claim: the nested development ratios as the quantitative estimate; the prospective point estimate and interval with power and the minimum detectable effect at the achieved n, as a check of direction; and that the evidence chain prevents look-ahead (with the leak audit). Do not claim: operational value or savings, anything from H2 or H3 if they do not reject, season-general performance, HGB versus Ridge, that development is free of selection, or anything about NESO's skill from uncalibrated B5. Avoid "validated", "proven", unqualified "outperforms", "significant" for any secondary result, "a trend towards", "real-world performance" and "deployable". State that B1 and B2 differ by 0.4% at a 15-day lag: official-cost persistence at that lag adds nothing beyond seasonality.

## 10. Controls against unintentional gaming
- Freeze witness: the email in section 0, sent before the next poll after the freeze is prepared.
- Before the freeze, outcome feeds are checked with metadata only (`resource_show`, row counts, settlement-period counts per date); no outcome record for a sample day is read.
- src/271 records the commit, working-tree state, per-script SHA-256 for src/24x to 25x and 271, the pip freeze hash and the SHA-256 of the candidate forecast for each day from 19 Oct. Freeze at a clean commit and keep the tree clean for src/, tests/ and docs/.
- Capture time and per-record publication time are both checked against the cut-off; the 00:05 refusal test exists (tests/test_verify_and_late_capture_refusal.py).
- The poll log and its snapshot hashes are pushed to the remote with each day's results, so the retrieval history is not only a local file.
- One fixed secondary table is published in full.
- A verify script recomputes every hash from raw payloads (src/269).

## 11. Status of open items at the freeze (25 October 2026)
1. Vintage-leakage diff (docs/268), including DC history-CSV values against the development availability rule: NOT DONE (plan only).
2. Scoring script: src/246 exists and is covered by tests/test_prospective_clean_pipeline_e2e.py; a dedicated run on development data and fake outcomes: NOT DONE.
3. Fallback proven by a deliberately broken source on a rehearsal run: NOT DONE. Clock change: passed live on 25 Oct (50-period day).
4. 23:15 safety run: NOT BUILT. Daily push: BUILT for the laptop (result files pushed before the cut-off); NOT BUILT for the server. Server RFC 3161 timestamp: NOT BUILT.
5. Shadow-arm runners S1 to S4: NOT STARTED. Under section 8 each starts on the first delivery day after its runner is committed and tested.
6. B2 age field in src/271: NOT BUILT; src/271 saves `b2_dates_used`, so the age is computed from it for every day.
7. DC history-CSV parsing: uses pandas `format="mixed", dayfirst=True`, with a test for a DD/MM/YYYY row only; explicit per-format parsing: NOT BUILT. Interconnector count-0 days: development frequency of 0 is 14.4% of days; on 19 Oct the latest trade in the feed was published on 16 Oct; per-day `excluded_published_at_or_after_cutoff` audit: NOT DONE.
8. Citations: verified to exist (report/drafts/review_log.md): Harvey, Leybourne and Newbold (1997); Kiefer and Vogelsang (2005); Coroneo and Iacone (2020); Politis and Romano (1994); Maurer, Hothorn and Lehmacher (1995, secondary citations only). Diebold and Mariano (1995): standard, page numbers to check. NOT VERIFIED: Kiefer, Vogelsang and Bunzel (2000); Lazarus, Lewis, Stock and Watson (2018); Westfall and Krishen (2001); Ehm, Gneiting, Jordan and Krüger (2016); FreeTSA.
9. Calibrated B5c: NOT DONE.
None of these items changes a hypothesis, arm, metric, test or sample rule.
