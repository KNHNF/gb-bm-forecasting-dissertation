# 261 freeze record (FINAL)

Prepared 2026-10-25T09:08:32.778254+00:00. Freeze time (UTC): 2026-10-25T09:08:18Z (commit fb2a76eff4722cdc3c877541ab78a161636c568c, tag protocol-261-v6-frozen).

- Protocol: `docs/261_prospective_evaluation_protocol_v6_DRAFT.md` SHA-256 `975897438dc7f0aef81a73efb473b6f4852ad013b3a2fd37b5208f3562275202`
- Git HEAD `fb2a76eff4722cdc3c877541ab78a161636c568c` (## main...origin/main [ahead 1]); dirty under src/tests/docs: 5
- Forecast manifest SHA-256 `aab09f795a6359dfa72baed446c0f6f0975aa2d3f9ed5025d6ba61d0e31ac525` (13 files)
- Environment now: Python 3.11.13, pip freeze `c579c7d9c80323d2e48a568902fcad5913a66af5e00919248ea8bcf78cd5d596`, numpy config `dc8982d28c25bd00baa8b03b8f504cdacf0d422ccfd62dc0b2b955978c76fcb6`
- Days whose recorded pip freeze hash is the SHA-256 of an empty string (environment not recorded): 2026-10-22, 2026-10-23
- NESO CKAN last_modified `2026-10-25T08:05:36.053280` (read 2026-10-25T09:08:33.656451+00:00, records read: 0)

## Poll log tail

```
2026-10-22T11:10:04.186765+00:00,poll_20261022T111004Z.parquet,149498,2026-10-11,11,fd18f4a8a5d9f0b43c14891574722fb6d8d5cfaae584c68e111b56e8b3417e29
2026-10-23T11:10:04.378656+00:00,poll_20261023T111004Z.parquet,149498,2026-10-11,12,fd18f4a8a5d9f0b43c14891574722fb6d8d5cfaae584c68e111b56e8b3417e29
2026-10-24T13:07:13.388567+00:00,poll_20261024T130713Z.parquet,149498,2026-10-11,13,fd18f4a8a5d9f0b43c14891574722fb6d8d5cfaae584c68e111b56e8b3417e29
```

## Days

| Delivery | Scripts match now | pip freeze matches | Commit at capture | Payload manifests |
|---|---|---|---|---|
| 2026-10-18 | n/a | n/a | none | 6 of 6 |
| 2026-10-19 | False | True | 9017585fd | 6 of 6 |
| 2026-10-21 | True | True | e2286ce58 | 6 of 6 |
| 2026-10-22 | True | False | 26d7b8dd9 | 4 of 6 |
| 2026-10-23 | True | False | 26d7b8dd9 | 4 of 6 |
| 2026-10-24 | True | True | 1f8161ce8 | 6 of 6 |
| 2026-10-25 | True | True | b9cf4f59f | 6 of 6 |

## Forecast files

| Delivery | File | SHA-256 | Added in | Commit time |
|---|---|---|---|---|
| 2026-10-18 | `results/244_prospective_clean_forecast_2026-10-18.json` | `fae67a7c3164ea7a...` | 91ea3df | 2026-10-18T00:00:41+01:00 |
| 2026-10-19 | `results/244_prospective_clean_forecast_2026-10-19.json` | `d91f43c0ad333841...` | d5e5580 | 2026-10-18T23:51:12+01:00 |
| 2026-10-21 | `results/244_prospective_clean_forecast_2026-10-21.json` | `23a4e04b2ed57b17...` | 1223cfe | 2026-10-20T23:49:32+01:00 |
| 2026-10-22 | `results/244_prospective_clean_forecast_2026-10-22.json` | `49ab39bfcdcd2ab0...` | b9cf4f5 | 2026-10-24T14:03:34+01:00 |
| 2026-10-23 | `results/244_prospective_clean_forecast_2026-10-23.json` | `1188f7caacefa48c...` | b9cf4f5 | 2026-10-24T14:03:34+01:00 |
| 2026-10-24 | `results/244_prospective_clean_forecast_2026-10-24.json` | `9a803e764b619dfa...` | 2bbf24c | 2026-10-23T23:49:28+01:00 |
| 2026-10-25 | `results/244_prospective_clean_forecast_2026-10-25.json` | `c04b59a4630883e3...` | c93bbd9 | 2026-10-24T23:49:26+01:00 |
| 2026-10-19 | `results/271_prospective_baselines_2026-10-19.json` | `9698a20c11b1e7dd...` | d5e5580 | 2026-10-18T23:51:12+01:00 |
| 2026-10-21 | `results/271_prospective_baselines_2026-10-21.json` | `2559add53d09198b...` | 1223cfe | 2026-10-20T23:49:32+01:00 |
| 2026-10-22 | `results/271_prospective_baselines_2026-10-22.json` | `d38c976b7aec85fb...` | b9cf4f5 | 2026-10-24T14:03:34+01:00 |
| 2026-10-23 | `results/271_prospective_baselines_2026-10-23.json` | `c44c4b847523469f...` | b9cf4f5 | 2026-10-24T14:03:34+01:00 |
| 2026-10-24 | `results/271_prospective_baselines_2026-10-24.json` | `7ab2524d1f84136d...` | 2bbf24c | 2026-10-23T23:49:28+01:00 |
| 2026-10-25 | `results/271_prospective_baselines_2026-10-25.json` | `d8076f3ef14563ce...` | c93bbd9 | 2026-10-24T23:49:26+01:00 |
