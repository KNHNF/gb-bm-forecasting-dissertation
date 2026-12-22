# Holiday input sensitivity, 21 December 2026

Exploratory and run after the outcomes were known. It does not replace the frozen 14 December score.

Training used national Total plus local weights (0 to 2). Live captures used one truncated page (0 to about 0.43).
`python src/290_holiday_sensitivity.py` refits the issued pipeline on the same 1,510 rows and changes only the live holiday value.

| Model | Dates | MAE issued | MAE with training-consistent holiday value |
|---|---:|---:|---:|
| Ridge | 35 | GBP 10.844m | GBP 10.955m |
| HGB | 35 | GBP 9.581m | GBP 9.564m |

- Inputs are the server snapshots copied on 21 December, plus the laptop file for 21 October. Each one matches the `snapshot_sha256` in its issue record.
- The refit reproduces both saved forecasts on all 38 issued dates (relative tolerance 1e-6).
- The 22 inputs hold no missing value on any of the 38 dates.
- The truncated value is recomputed as the first 32,000 calendar rows. It matches all 26 archived captures; for the other nine dates it is inferred.

Needs the ignored training table, snapshots and raw captures, so it does not run from a clean clone. `per_day.csv` and `summary.json` hold the outputs.
