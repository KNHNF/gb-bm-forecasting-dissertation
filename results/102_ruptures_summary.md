PELT change-point detection (ruptures, l2 cost, BIC-style penalty), a second, independently-implemented method from src/71 and src/74's sup-Welch-t test.

Raw daily loss: 13 total breakpoints across 3 models ({'lear': 7, 'lstm': 3, 'xgb': 3}).
Deseasonalised daily loss: 3 total breakpoints across 3 models ({'lear': 1, 'lstm': 1, 'xgb': 1}).
Share of raw breakpoints falling in a seasonal-transition month (Mar/Apr/Sep/Oct/Nov): 92.3%

Reading: PELT does not assume a single break exists, unlike src/71's sup-Welch-t test. If it finds MANY breakpoints in the raw series concentrated in seasonal-transition months, and MATERIALLY FEWER in the deseasonalised residual, this independently corroborates the src/74 finding (recurring annual cycle, not a one-time structural break) with a different algorithm entirely, not just a rerun of the same test.