# DC feature ablation development protocol

Compare full wider clean features with the same group excluding only the four DC requirement features. Use saved clean development table dates through 27 September 2025, the same 15-day label embargo, 30-day refits, 365-row minimum training history, Ridge and histogram gradient boosting settings as `234`.

Primary feature-value test: compare full-wider and no-DC predictions only on their matched delivery dates, separately for each model, using MAE and two-sided Diebold-Mariano absolute-error tests with Newey-West lag 7. Apply Holm correction across the two tests.

Coverage result: report each arm's own eligible and scored dates separately. Do not compare MAE across unmatched windows. No final holdout is opened or scored.
