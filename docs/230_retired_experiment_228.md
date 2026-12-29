# 230: RETIRED experiment: 228 final daily confirmation

Recorded by Grok Bot on 2026-10-15 at about 22:35 BST, on Karan Homayounfar's decision. No files were deleted, moved or overwritten; this note only marks them.

## Status: RETIRED. INVALID for final performance claims
The 228 final daily confirmation (holdout 2025-09-28 to 2026-10-06, opened once at 2026-10-15T21:28:41+01:00), its protocol docs/227 and addendum docs/227a, and the reproducibility pack report/repro_pack_daily/ are a **retired experiment**. They must not be used for any final performance claim.

## Reason
The selected model and two baselines use Elexon D-3 EBOCF cost features (207). The Elexon indicative-cashflow endpoint serves only the **latest** version, so the vintage that was actually available at the D-3 cut-off **cannot be reconstructed**. docs/229 shows that 207 stored post-cut-off versions on 34 settlement dates. These reach d3_elexon_bm_cost_gbp and d3_elexon_bm_cost_7d_sum on 113 feature rows (82 development, 31 holdout). For all other dates, the as-of vintage cannot be proven either.

## Files covered (SHA256, read-only hashed about 22:35 BST)
| file | SHA256 |
|---|---|
| src/228_final_daily_confirmation.py | `4e165d0d30683e35c2c687806692be22ca7ba6ae38af5974b421d6f9ae68f341` |
| docs/227_daily_protocol_reset.md | `88fa52ac6feb3224d1ffaf62c8142741bc1c242b051c3a451face7956100c150` |
| docs/227a_protocol_addendum_marker_fix.md | `550a7a06619792e5805512e2b60348fb3505f392e76414ec602f97c9d9e87d8f` |
| docs/229_late_vintage_provenance_note.md | `d3e759b0d907b0e0bbb9f5fc48f0ab56390aa3421894cfc56eb08ac8d5c9b0f6` |
| results/228_final_holdout_dm.csv | `e06f588267395fdfd5a29e8cc2a6daaee961ae6df1f42ee7d2e341580d615d5b` |
| results/228_final_holdout_metrics.csv | `caf1859355bd201c214dbe6a817b9e7af46e80cc2d0af362bd7019de1850a4c5` |
| results/228_HOLDOUT_OPENED.json | `e372d07132680193498ce2535ae3299f22e297bf267734963107c16efb9e28a4` |
| results/228_refit_log.csv | `eec3295fe3dd0f64da52baa67553fe3bd2cbf00e9ff901420bdbda49cef850bc` |
| data/processed/228_final_holdout_predictions.parquet | `bc7d6fc5f8693fee5cd4f6fea40415bc81775a5d73dcdfb6a4736cb3eed69166` |
| report/repro_pack_daily/commands.md | `3929bfadaa696f2876a805c1b2732d7c485a832f0e907fc110789bd00b4bf1f1` |
| report/repro_pack_daily/dm_tests.csv | `e06f588267395fdfd5a29e8cc2a6daaee961ae6df1f42ee7d2e341580d615d5b` |
| report/repro_pack_daily/dm_tests.md | `ebb554640d61f4207dde41eb8b9579235184658ac9c1055386c5b7879b5da45e` |
| report/repro_pack_daily/feature_manifest.csv | `b4484176c2690f690b697efd5f48e98af27d9708075c515fa43554e837282f3a` |
| report/repro_pack_daily/fig_holdout_mae_bars.png | `73fe01b15570a385b4f9e901cb3f1d364184a1bbb5da3c30ecbd29f050193418` |
| report/repro_pack_daily/fig_holdout_timeseries.png | `9a5a5727d8108c2508e1c7c5afb6dedbc0fe21c67b64b70a1a42d7f8d49da45b` |
| report/repro_pack_daily/figure_list.md | `64c4c504e75e2fdde91914aa01874e753960367a913d5a94a040d5881c1a89ac` |
| report/repro_pack_daily/final_metrics.csv | `caf1859355bd201c214dbe6a817b9e7af46e80cc2d0af362bd7019de1850a4c5` |
| report/repro_pack_daily/final_metrics.md | `2600a567c56714e23c3cd4173bcc71c7bef88eeeeace1ffb60d9d93b521f53e8` |
| report/repro_pack_daily/hashes.csv | `e8c250e0698e83c1e565621aa736caa7cc956f057ca70cc27cd4aabd7cfcf7e1` |
| report/repro_pack_daily/pytest_test_final_daily_confirmation.log | `f3d1eb9150f8b90151d6609aeb322f9ba0cf6b593f3ef8965e02690876dffa96` |
| report/repro_pack_daily/pytest_test_h48_sp_target_asof.log | `67da9a521c60bae5ea84da3ef68c412006b31025ac24f8ce74c02a3963c9f297` |
| report/repro_pack_daily/README.md | `ee85104c5b364e8b9f28afbf60a86a7eb688c5ca3471fdfcc7735f60854249de` |
| report/repro_pack_daily/refit_log.csv | `eec3295fe3dd0f64da52baa67553fe3bd2cbf00e9ff901420bdbda49cef850bc` |
| report/repro_pack_daily/requirements_freeze.txt | `52fccfe7fbd1f3f11ab2af9685bf4660e9922b0da5485f34f998edeb82ca25cb` |
| report/repro_pack_daily/source_publication_evidence.md | `605bfb2a4c9eafdee3911a5d0d87a4589cc95b9107fb4fec163b155633b5e7b3` |

## Rules going forward
- Do not cite 228 metrics as the dissertation's final daily result. They may only be described as a retired experiment, with this reason.
- Do not re-run 228. Its marker file stays in place so a re-run is blocked.
- See docs/231_handover_after_retirement.md for feature validity and open questions.