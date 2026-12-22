# Repository map for a prospective reader

This is a guide to the current daily-cost dissertation artefact. It does not replace the frozen [protocol](261_prospective_evaluation_protocol_v6_DRAFT.md) or the [evidence map](prospective_evidence_map.md), and it does not certify that the working tree is ready to publish.

| Place | What is there | Reading rule |
|---|---|---|
| `src/` | Numbered data, feature, model, verifier and scoring modules. `244` writes the clean forecast, `248` and `249` capture and merge late inputs, `269` verifies saved evidence, `271` writes baselines and `277` scores only after outcomes are permitted. | Use the protocol and evidence map to distinguish frozen prospective code from later experiments. A higher script number is not automatically a replacement. |
| `scripts/run_daily_chain.py` | Schedule-facing wrapper for evening capture, late capture, verification and the result push. | The original scheduled job ran on OVH. Running this locally can create new dated evidence, so use the saved JSON and read-only verifier to inspect an existing date. |
| `results/` | Compact experiment outputs, dated write-once forecast and baseline JSON, and other analyses. | Read the prefix, date and linked method before quoting a number. `18_*` to `20_*` are old daily experiments, `08_*` is the different half-hourly proxy, `266_*` is Development, `274_*` and `275_*` are post-hoc, and `244_*` and `271_*` are Prospective predictions. A score requires an authorised `277_*` result. |
| `data/raw/`, `data/external/`, `data/derived/`, `data/processed/` | Downloaded inputs, raw live payloads, snapshots and generated tables. | The raw inputs and training tables are excluded. A clean checkout cannot reconstruct every saved live forecast or rerun every raw-hash check. National Gas SAP and its derivatives require licence review before copying. |
| `docs/` | Frozen protocol, source and method notes, dated state records, evidence map and this reader map. | A dated note describes what was known then. The frozen protocol controls scoring rules; later notes disclose deviations and implementation state. |
| `tests/` | Unit and integration checks for source timing, write-once files, joins and model steps. | A passing test checks code behaviour, not source licence, data availability, a specific OVH run or live forecast accuracy. |
| `report/` | Figures, local Markdown draft, Word builder and the assessed report work. | `report/drafts/` and most `report/scripts/` are ignored. The repository link supplied with an assessed report is separate from the Blackboard report submission. The current public tree should not imply the report or its ethics appendix is included. |
| `literature/` | Local PDFs and source notes. | Ignored and kept local; the MIT code licence does not grant redistribution rights for the papers. |
| `service/`, `tools/`, `stage3/` | Supporting or exploratory code and tools outside the frozen headline chain. | Do not infer that these produced the current report result from their presence alone. Check their own documentation and output links. |

## OVH and laptop provenance

OVH was the routine producer of the live captures and saved result JSON. The frozen two-machine rule selects a verified OVH file over a same-date laptop file, with a laptop fallback if the OVH evidence does not pass. For the dissertation sample, the official 21 October record is from the laptop; the official 22 October to 27 November records are from OVH. The read-only verifier passed 39/39 for each of these 38 dates on 11 December 2026. This verifies file consistency and timing, not forecast accuracy. The local untracked 26 October laptop pair differs from the official OVH pair, although its forecast and baseline values are within the frozen numerical tolerance. Do not stage that local pair as the official copy. The [evidence map](prospective_evidence_map.md) gives the full route from source payload to later outcome.

## Public-copy boundary

The `LICENSE` covers this repository's software. It does not clear third-party data, PDFs, the ethics record, private logs, keys or assessed drafts. Review the exact files and Git history before any push or visibility change. The local release review is under `report/drafts/` and is deliberately not part of the public tree.
