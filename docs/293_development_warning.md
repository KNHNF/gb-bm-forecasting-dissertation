# Advance warning of high daily balancing expenditure

This exploratory replay addresses FR3 on development dates. The original prospective system issued point forecasts only. No live warning or financial benefit was evaluated.

## Decision rule fixed before this replay

Use the saved time-ordered selector prediction for day D from 265. Take the last 120 matched costs dated no later than D minus 15 calendar days. Use their 90th percentile with linear interpolation. Warn when the forecast exceeds that threshold. Count an event when the observed cost exceeds the same threshold. Equality triggers neither. Without 120 observations, abstain.

The persistence comparison uses the most recent eligible cost as the forecast. Both methods use the same thresholds and dates. This is a relative high-cost definition. It does not estimate a sudden change from yesterday.

## Results

The input SHA-256 matches results/265_nested_manifest.json. The 779 rows end on 27 September 2025. After 134 warm-up rows, 645 matched days from 14 November 2023 to 27 September 2025 remained. There were 62 events.

|Decision|Hits|False alarms|Misses|Correct negatives|Precision|Recall|
|---|---:|---:|---:|---:|---:|---:|
|Selector warning|23|18|39|565|56.1%|37.1%|
|Latest eligible cost|8|44|54|539|15.4%|12.9%|

Of 41 warnings, 23 were followed by a high-cost day. Of 62 high-cost days, 39 received no warning. A quiet signal cannot rule out a costly day.

## Reproduce offline

Run from the repository root with pandas and pyarrow installed.

```console
python src/293_development_warning.py
python src/293_development_warning.py --date 2023-11-14
python src/293_development_warning.py --date 2023-11-14 --reveal
```

The first date command prints only the decision and inputs. The reveal command adds the observed outcome. This demonstrates a saved forecast at an earlier decision time. The underlying file already contains outcomes.

The development history was previously examined. The delay approximates publication availability. It cannot certify the original source vintages, completeness or historical holiday definition. The rule uses matched observations, not consecutive calendar days. No thresholds were tuned against this result. The rolling threshold differs from the fixed levels in the retrospective error analysis. The holdout and prospective sample are excluded. Agree the costs of false and missed warnings with users before any prospective trial.
