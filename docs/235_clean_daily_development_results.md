# Clean daily development results

## Status

This note reports only the fixed development screen in `234`. It is not a final holdout result and does not replace the retired `228` experiment. The screened delivery dates end on 27 September 2025. No date from 28 September 2025 onwards was opened or scored.

The protocol is frozen in `docs/234_clean_daily_development_protocol.md` with SHA256 `12327e31b943d1b4f1b010125707c810eec25eb5da2cc3a90e55a959fc51d9c1`.

## Main result

On the identical 779-day wider-feature window, wider timestamped features reduced MAE relative to the core valid feature group for both pre-specified machine-learning models:

| Model | Core MAE | Wider MAE | Change | Holm-adjusted p-value |
|---|---:|---:|---:|---:|
| Ridge | GBP 3.48m/day | GBP 2.64m/day | -24.2% | <0.0001 |
| Histogram gradient boosting | GBP 3.74m/day | GBP 2.55m/day | -31.8% | <0.0001 |

The tests use matched delivery dates and a Diebold-Mariano test on absolute errors with Newey-West lag 7. Holm adjustment is applied within the source-addition comparison family. Figure `results/236_clean_daily_wider_vs_core_matched_mae.png` visualises these two comparisons.

## What the result does and does not show

- It supports retaining the wider valid timestamped feature group for later development.
- It does not establish final forecast performance, operational savings, or a selected final model.
- The BR group has only 157 matched development days. It did not provide a statistically supported change beyond the wider group in this screen.
- Raw MAE values across groups are not directly comparable because their availability windows differ. The source-addition tests use aligned dates to avoid this problem.
- Ridge and histogram gradient boosting have not yet been tested head-to-head under a separately specified model-selection comparison.

## Evidence files

- `results/234_clean_daily_development_predictions.parquet`: fixed development predictions.
- `results/234_clean_daily_development_manifest.json`: protocol and input hashes.
- `results/235_clean_daily_development_metrics.csv`: per-group descriptive metrics.
- `results/235_clean_daily_development_dm.csv`: matched-date comparisons and adjusted p-values.
- `src/235_clean_daily_development_comparison.py`: scoring and comparison code.

## Next decision

Keep Ridge and histogram gradient boosting in the clean candidate shortlist. Before any later confirmation protocol, run a pre-specified, matched-date head-to-head development comparison and decide whether the small BR window should remain a separate sensitivity only.
