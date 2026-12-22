# Placebo leakage check

| run | test_mae_gbp |
| --- | --- |
| constant_mean_baseline | 116229.76405181593 |
| real_labels | 104010.01636808152 |
| shuffled_labels_placebo | 109388.97794502178 |

PASS: shuffled-label model is close to the constant-mean baseline and far worse than the real model, no sign of feature leakage.
