# Dissertation evidence map (10 December 2026)

This is a navigation map, not a second protocol or a scoring record. The frozen rules are in [protocol 261 v6](261_prospective_evaluation_protocol_v6_DRAFT.md) and [its freeze record](../report/freeze/261_freeze_record_FINAL.md). For dated exceptions, use the protocol's deviation log and the latest `HANDOFF.md` entry. The report source is `report/drafts/report_v2_own_voice.md`, which is local only. No prospective accuracy is claimed here before the permitted scoring run.

## Which evidence supports which claim

| Evidence class | Source of truth | Use in the report |
|---|---|---|
| Development, nested selection | `results/266_nested_vs_baselines_tests.csv` and protocol 261 section 7b | Historical Ridge versus B1 to B6, 779 matched days. It does not establish live accuracy. |
| Development, post-hoc | `results/274_leakage_premium_metrics.csv`, `results/275_component_shares.csv`, `results/275_component_errors.csv` and their `docs/274_*` and `docs/275_*` notes | Leakage and component-error descriptions, labelled post-hoc. These are not frozen prospective hypotheses. |
| Prospective forecasts | `results/244_prospective_clean_forecast_YYYY-MM-DD.json` | Write-once Ridge and HGB values, training rows and last training label for a delivery day. |
| Prospective baselines | `results/271_prospective_baselines_YYYY-MM-DD.json` | Write-once B1 to B6 values, fallback flags and source provenance for that day. |
| Prospective outcome and score | First-published NESO daily cost, then `src/277_score_protocol261.py` output `results/277_protocol261_score_<tag>.json` and `results/277_protocol261_daily_<tag>.csv` | Only a permitted, dated real run can fill report section 6.3. [Scoring note](277_scoring_script_note.md) describes the input and exclusions. |
| Secondary proxy track | `results/08_model_comparison_h48.csv` and `results/06_target_reconciliation.csv` | Half-hourly sensitivity evidence only. Its target and time unit differ from the official daily-cost headline. |

The old daily experiment in `results/18_*` to `results/20_*`, the retired 228 confirmation and the older proxy headline are provenance, not current dissertation performance claims. Do not substitute their metrics for a missing prospective result.

## Live data flow and machine roles

| Step | Producer and stored output | What it proves or limits |
|---|---|---|
| Evening capture | OVH cron calls `scripts/run_daily_chain.py evening`; adapters `src/252`, `src/255`, `src/256` and `src/258` write raw source files and four manifests under `data/raw/prospective_clean_source_payloads/D/`. | Source values, availability times and raw-file hashes for delivery day D. The raw folder is gitignored. |
| Late capture | OVH late job waits for the valid London capture window, then `src/248` and `src/257` add demand/wind and interconnector manifests in the same folder. | Six manifests are needed before merge. A missing manifest means no valid snapshot or forecast for that run. |
| Snapshot | `src/249_merge_clean_snapshot_evidence.py` checks the manifests and raw hashes, then writes `data/raw/prospective_clean_snapshots/D/snapshot.json` once. | The exact 22 model inputs and their capture evidence. The snapshot is gitignored. |
| Forecast and baselines | Frozen `src/244_write_prospective_clean_forecast.py` and `src/271_capture_baselines_and_provenance.py` write the two dated JSON files in `results/` once, before the cut-off. | Saved predictions, input hash, creation time and training-window metadata. The live training table stopped at 6 October 2026, a disclosed protocol deviation. |
| Verification and external record | `src/269_verify_prospective_evidence.py` checks raw hashes, six manifests, snapshot values and forecast timing. The OVH job then commits and pushes result JSON to `server-evidence` when configured. | A passing local check tests file consistency. A Git commit time supplies an outside timestamp when a push occurred. Neither check establishes model accuracy or a fresh training window. |
| Outcome and scoring | A separately obtained first-published NESO outcome file feeds `src/277_score_protocol261.py` once under the frozen analysis rules. | The scorer lists included and excluded dates, then compares saved forecasts with outcomes. Do not construct or run this step early. |

`D` means the delivery date, not the date on which the late job started. The cut-off is 00:00 Europe/London at the start of D. See `scripts/run_daily_chain.py` for current step order; use the frozen protocol for admissibility and test rules.

## Which machine's file is authoritative

- 18 and 19 October were rehearsal dates. 20 October was missed and was not backfilled.
- 21 October was captured on the laptop. The 22 and 23 October sample files came from OVH because the laptop missed those nights. Their raw server copies are under `data/raw/prospective_server_payloads/`; the report notes that those two days lack an outside timestamp.
- The frozen two-machine rule chooses the OVH file when its evidence passes verification, otherwise the laptop file. OVH later became the routine capture machine; deviation D11 records server pushes from delivery 26 October. The OVH `server-evidence` branch is the outside record for those pushes. A same-date laptop file is not automatically the official one.
- For the full 21 October to 27 November dissertation sample, the official 21 October record is the laptop pair and the other 37 are OVH pairs. A read-only run of the evidence verifier on 11 December passed 39/39 for every date. This does not test forecast accuracy or whether all raw OVH payloads are present in a clean public checkout.
- Before scoring or quoting a count, reconcile each date against the machine rule and run the verifier against that date's complete raw payloads and snapshot.

## Clean checkout and public-copy boundary

A clean checkout does not include the gitignored raw payloads, snapshots, training tables, report draft, ethics attachment or server logs. It can inspect tracked forecast and baseline JSON and the frozen code, but it cannot independently repeat every raw-hash check or rebuild historical models without separately supplied inputs. The report must state this limit rather than imply full reproduction from the public repository alone.

The National Gas SAP input and derived contribution data need a licence decision before any public copy. Raw payloads, local paths, logs, credentials, ethics records and assessed report drafts need a separate release review. This map does not authorise changing repository visibility, deleting files or moving evidence.
