# Frozen prospective score, 14 December 2026

Read-only evidence for the Protocol 261 score in Chapter 6.3. Nothing here is rerun or refitted.

| File | Content |
|---|---|
| `outcomes_35_14dec2026.csv` | First complete NESO daily cost for the 35 eligible dates, with poll hash and publication time |
| `poll_selection.csv` | Which archived poll supplied each outcome |
| `forecasts/` | The 38 saved forecast (244) and baseline (271) files issued before each cut-off |
| `277_protocol261_score_dissertation_look.json` | The frozen score, including the outcomes hash |
| `push_times.csv` | For each forecast, the first GitHub push before the deadline that held the same forecast and baselines |

`push_times.csv` was copied from the activity log of the private repository on 23 December 2026. It has 38 rows, of which 34 have a push time. 22 to 25 October have none. `branch` and `pushed_commit` refer to the private repository, so this copy cannot confirm the times against GitHub. The two SHA-256 columns are for the files in `forecasts/` as committed (LF line endings).

Check from a clean clone:

```
pip install -r requirements.txt
python evidence/frozen_score_14dec2026/verify.py
```

It checks the outcomes hash against the score file, then recomputes MAE and bias for Ridge, HGB and B1-B6 on the 35 dates. Exit code 0 means every arm matches the frozen score.

Data: NESO Open Data Licence v1.0 (Supported by National Energy SO Open Data). Baselines B4/B6 are derived from Elexon BMRS data, Elexon Limited copyright and database right 2026.
