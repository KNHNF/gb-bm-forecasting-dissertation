# Fresh label sensitivity, 21 December 2026

Exploratory, one specification, run after the outcomes were known. It does not replace the frozen 14 December score.

The live refits used a training file that ended on 6 October, so the registered 15-day label rule was not followed from 5 November.
`python src/291_fresh_label_sensitivity.py` refits both models with every scored day that was at least 15 days old and published before the forecast was issued.

| 20 changed dates | Ridge issued | Ridge fresh | HGB issued | HGB fresh |
|---|---:|---:|---:|---:|
| MAE, GBP m/day | 11.240 | 10.724 | 10.544 | 10.404 |
| Signed error, GBP m/day | -9.947 | -8.730 | -8.037 | -7.028 |
| Actual-on-forecast slope | 2.75 | 2.47 | 1.43 | 1.24 |

Over all 35 dates Ridge MAE moves from 10.844 to 10.550 and HGB from 9.581 to 9.501.

**The stale file was a real fault, but it explains only a small part of the underforecasting.** The benchmarks were not refitted, so this says nothing about ratios. Days from 7 to 20 October were not added, because no inputs were issued for them.

Needs the ignored training table and snapshots, so it does not run from a clean clone.
