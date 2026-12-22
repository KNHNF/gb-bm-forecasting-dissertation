# Wider clean-feature model-selection result

## Scope

This is the single comparison specified in `docs/237_wider_model_selection_development_protocol.md`. It uses fixed saved predictions only. It is development-only and does not open any final holdout.

## Result

Across 779 matched delivery days from 2 July 2023 to 27 September 2025, histogram gradient boosting had MAE of GBP 2.55m/day and Ridge had MAE of GBP 2.64m/day. The 3.1% lower HGB MAE is not statistically supported by the pre-specified Diebold-Mariano test on absolute errors (statistic 0.894, two-sided p=0.371).

Therefore, neither model is selected. Ridge and histogram gradient boosting remain in the clean daily candidate shortlist.

## Coverage implication

The wider set has 1,162 valid development days before 28 September 2025. The DC four-day requirement forecast is the coverage-limiting wider source: excluding it increases valid pre-exposure days to 1,323. This does not show that DC should be removed. The next screen must test the full wider set against the no-DC set on matched dates, while separately reporting the longer history enabled by the no-DC set.

Evidence: `results/237_wider_model_selection_development.csv`, `results/237_wider_model_selection_development_manifest.json` and `results/238_wider_feature_coverage_attrition.csv`.
