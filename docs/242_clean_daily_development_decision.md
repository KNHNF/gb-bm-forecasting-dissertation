# Clean daily development decision

## Evidence boundary

This decision uses only development predictions ending on 27 September 2025. It does not use the retired `228` result or any later delivery date.

## Feature decision

Use the full wider clean feature set as the main candidate: calendar, school holiday, earliest WINDFOR, DGWS solar and wind, NDF demand, DC four-day requirement, timestamped interconnector trades and National Gas SAP.

On the 779 matched wider dates, it improved on the core group by 24.2% for Ridge and 31.8% for HGB, both Holm-adjusted p<0.0001. The no-DC ablation provides 931 scored days but is worse than full wider on the common window: 11.5% for Ridge (Holm p=0.0005) and 6.6% for HGB (p=0.0851). Keep no-DC only as a longer-history sensitivity.

## Model decision

Keep Ridge and HGB. HGB has 3.1% lower wider-group MAE, but the direct test has p=0.371, so it does not justify choosing HGB over Ridge.

## BR decision

Keep BR as a short-window sensitivity, not a main candidate. Its 157-day matched comparison provides no supported incremental gain beyond wider features: Ridge -0.6% (Holm p=1.0), HGB +2.6% (Holm p=1.0).

## Requirements before final evaluation

1. Freeze a new protocol after this decision, naming the exact candidate arms, final metrics, statistical comparisons and a future untouched delivery window.
2. Preserve each live input and its publication time before delivery. A future raw Elexon vintage capture is available through `src/232_capture_elexon_d3_vintage.py`, but is not part of the clean candidate until sufficient prospective evidence exists.
3. Score the later outcome only once its official target label is published, without changing the saved forecast.
4. Report development, sensitivity and prospective final evidence separately.
