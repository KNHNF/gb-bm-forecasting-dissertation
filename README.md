# Forecasting Daily GB Balancing Costs Using Machine Learning

I forecast the total cost of balancing Great Britain's electricity system for the next London calendar day. The forecast uses information captured before midnight. The target is the sum of NESO's six published cost categories, including constraints, reserve and frequency control.

## Can a warning identify expensive days?

The [development replay](docs/293_development_warning.md) caught 23 of 62 high-cost days. It raised 18 false alarms and missed 39 events. Using the last eligible cost caught eight and raised 44 false alarms. The prospective trial issued no alerts.

With pandas and pyarrow installed, show a decision before revealing its outcome.

```console
python src/293_development_warning.py --date 2023-11-22
python src/293_development_warning.py --date 2023-11-22 --reveal
python src/293_development_warning.py
```

## Check the result offline

On 26 November 2026, Ridge forecast GBP 17.59m. The published total was GBP 73.82m. The GBP 56.23m shortfall measures forecast error. The study measured no financial loss or savings.

Ridge underforecast on 24 of 35 scored days despite beating all three primary benchmarks. An analyst can inspect a miss using the saved forecasts. The expensive-day comparison uses observed costs after delivery. It cannot validate an advance warning or set a contingency budget.

Run these commands from the repository root with Python 3.11 and pandas installed. They need no API access or training data.

```console
python scripts/viva_demo.py spikes
python scripts/viva_demo.py chain
python scripts/viva_demo.py score
python scripts/viva_demo.py tamper
```

The [verifier](evidence/frozen_score_14dec2026/verify.py) checks the outcome hash and recomputes eight errors and biases. The tamper example changes a temporary copy. A matching hash cannot confirm training freshness. The [partial update](results/291_fresh_label_sensitivity/README.md) reduced the mean shortfall from GBP 9.95m to GBP 8.73m on 20 affected days. This exploratory check leaves the frozen score unchanged.

The MIT licence covers code. Check third-party terms before reusing data. Supported by [National Energy SO Open Data](https://www.neso.energy/data-portal/neso-open-licence) (NESO Open Data Licence v1.0). Contains BMRS data (c) Elexon Limited copyright and database right 2026. See the [BMRS licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/). Gas price source: National Gas Transmission. Renewable energy planning metadata (`results/114_repd_raw_manifest.csv`) uses DESNZ Renewable Energy Planning Database (REPD) data under the Open Government Licence v3.0. The GB station map (`results/figures/gb_station_map.png`) uses Natural Earth and OpenStreetMap base layers. The original training table is excluded.

## About this copy

This repository is a clean export of the dissertation repository. It has no earlier history, and some working files are left out. The dated commit history is in a private repository. I can give the module markers access to it on request.

## What you can and cannot check here

You can check two things from this repository:

- The protocol file matches the SHA-256 in the [freeze record](report/freeze/261_freeze_record_FINAL.md), which starts `97589743`. Run the command below.
- The saved forecasts and outcomes reproduce the 14 December score. Run `python evidence/frozen_score_14dec2026/verify.py`.

```console
python -c "import hashlib; print(hashlib.sha256(open('docs/261_prospective_evaluation_protocol_v6_DRAFT.md','rb').read()).hexdigest())"
```

You cannot check these things from this repository:

- **When the protocol was frozen.** A matching hash shows the content, not the date. The tag `protocol-261-v6-frozen` is in the private repository.
- **When the scoring script was committed.** Commit `26180c2` is in the private repository.
- **When each forecast was issued.** The GitHub push records belong to the private repository. They cover 34 of the 38 scored forecasts before the London midnight deadline. They do not cover 22 to 25 October. [The push times](evidence/frozen_score_14dec2026/push_times.csv) are copied here.
- **The raw source files behind a forecast.** They are not included, so `src/269_verify_prospective_evidence.py --delivery-date 2026-10-21` reports 0 of 2 checks passed here. On 23 December 2026 the same command passed 39 of 39 checks in the private repository.

## Start here

- [Repository map](docs/repository_map.md) explains the code and historical experiments.
- [Evidence map](docs/prospective_evidence_map.md) traces a forecast from the laptop or cloud server to the saved record.
- [Frozen evaluation protocol](docs/261_prospective_evaluation_protocol_v6_DRAFT.md) specifies the comparisons. The filename predates the freeze.

Across 779 historical days I selected a model again before each forecast block. [The selection log](results/265_nested_choices.csv) records 15 Ridge choices, 11 boosted tree choices and two calendar averages. The combined procedure averaged GBP 2.71m in absolute error per day. The prospective protocol fixes Ridge as the primary model. Five benchmarks enter the accuracy comparison. The monthly allocation (B5) is descriptive. See the [historical comparison](results/266_nested_vs_baselines_tests.csv), [input timing checks](results/274_leakage_premium_metrics.csv) and [component breakdown](results/275_component_errors.csv).

The prospective sample covers 21 October to 27 November 2026. Of 38 issued forecasts, 35 had complete outcomes at the 14 December deadline. Fixed Ridge had a mean absolute error of GBP 10.84m/day and was lower than each of the three primary benchmarks (calendar plus Elexon, Elexon alone, and wind and demand). Boosted trees, a secondary comparison, had a lower error of GBP 9.58m/day. Each forecast used a training table ending on 6 October. The nightly refit therefore used the same rows, contrary to the planned rolling update. See the [14 December score](results/277_protocol261_score_dissertation_look.json).

## Related public work

- [Paper reproductions](https://github.com/KNHNF/gb-energy-forecasting-reproductions) documents my attempts to reproduce the Lucas, Deng and Bunn studies. These informed the research design. I did not transfer their code into the daily model.
- [GB BM data client](https://github.com/KNHNF/gb-bm-data) contains reusable data access code extracted from this project.

## Earlier experiments

The earlier daily results numbered 18 to 20 are retained for provenance.

The separate `approx_cost_gbp` dataset combines accepted bid and offer volume with cashout prices at settlement-period resolution. It is an explicitly labelled proxy study, used for high-frequency error and spike-warning experiments. It is supplementary evidence, not the dissertation's headline target.

## Historical proxy reproduction

The pinned environment below was read from this repository's working Python environment (Python 3.11). Create a new environment and install the direct runtime dependencies:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`data/raw/` and `data/processed/` are gitignored. A clean checkout therefore needs the project's cached raw inputs, or a separately authorised run of scripts 01-04. Those fetch scripts call external APIs and are intentionally not invoked by the reproduction entry point. Note that `Dockerfile` also expects a local `data/processed/features.parquet`, which is not included in this public repository. The commands below reproduce the earlier settlement-period proxy study, not the current dissertation's frozen prospective comparison.

With `data/processed/features.parquet` available, run:

```powershell
python src/reproduce_headline.py --smoke
```

This runs the LEAR and XGBoost chain on ten test days and writes ignored smoke outputs. It verifies the executable path but does not recreate the report comparison. To reproduce the full proxy comparison, which is a long rolling evaluation and writes `results/08_model_comparison_h48.csv`, run:

```powershell
python src/reproduce_headline.py
```

The full command runs scripts 05, 06 and 08 at `--horizon 48`. Do not assume that every NESO, constraint-flow, risk or portfolio extension follows from this one command; each has distinct cached inputs and evaluation scope.

## Script catalogue

The catalogue below records earlier experiments and extensions. The current frozen prospective chain is mapped in the [evidence map](docs/prospective_evidence_map.md). Early scripts and results remain useful for provenance but do not supply the current headline result. The table covers scripts 01 to 47, including `05b`, `11b` and the separate target-reconciliation script.

Scripts 48 onward are later
sensitivity analyses, diagnostics, and data-source audits (feature
ablation, regime-switching, `ruptures` change-point checks, SHAP and
permutation-importance cross-checks, blocked cross-validation, REMIT/
BSUoS/regional-wind/wind-capacity/ETYS data audits, and the epftoolbox
DNN benchmark), each self-contained with its own docstring explaining
what it does and why.

### Data fetch and feature build

| Script | Purpose |
| --- | --- |
| 01 `01_fetch_system_prices.py` | Fetches BMRS DISEBSP prices and accepted-volume target inputs. |
| 02 `02_fetch_demand_outturn.py` | Fetches BMRS FUELINST demand outturn data. |
| 03 `03_fetch_generation_mix.py` | Fetches historical Carbon Intensity generation-mix data. |
| 04 `04_build_features.py` | Merges raw proxy inputs and engineers the settlement-period feature table. |
| 05b `05b_calib_sweep_table.py` | Collates LEAR calibration-window sensitivity outputs. |
| 06 `06_reconcile_target.py` | Validates the proxy target against published NESO balancing-cost data. |
| 09 `09_fetch_fou2t14d_history.py` | Fetches the publish-time FOU2T14D generation-availability archive. |

### Settlement-period proxy study

| Script | Purpose |
| --- | --- |
| 05 `05_lear_baseline.py` | Fits and evaluates the rolling LEAR baseline. |
| 06 `06_xgboost_model.py` | Fits and evaluates the rolling XGBoost model. |
| 07 `07_lstm_model.py` | Fits and evaluates the rolling LSTM model. |
| 08 `08_model_comparison.py` | Produces common-sample proxy metrics and comparisons. |
| 10 `10_streamlit_app.py` | Opens the local read-only proxy results viewer. |
| 11 `11_regime_spike_analysis.py` | Stratifies proxy errors by regime and expensive-period status. |
| 11b `11b_conformal_notes.py` | Records a non-training conformal-interval future-work scaffold. |
| 12 `12_export_static_dashboard.py` | Exports saved proxy metrics for the static dashboard. |

### Earlier NESO daily-cost experiments

| Script | Purpose |
| --- | --- |
| 14 `14_build_neso_daily_target.py` | Builds the audited daily NESO balancing-cost target. |
| 15 `15_audit_ex_ante_sources.py` | Writes the source-availability audit for the daily extension. |
| 16 `16_fetch_neso_day_ahead_wind.py` | Audits historic day-ahead wind records for leakage-safe use. |
| 17 `17_build_neso_daily_features.py` | Builds the separate leakage-checked daily feature table. |
| 18 `18_neso_daily_baselines.py` | Defines the daily chronological holdout and persistence baselines. |
| 19 `19_neso_daily_models.py` | Evaluates rolling daily Ridge and XGBoost models. |
| 20 `20_neso_daily_model_comparison.py` | Runs daily Diebold-Mariano comparisons on the NESO holdout. |
| 21 `21_neso_daily_intervals.py` | Creates checkpointed split-conformal intervals for the daily holdout. |
| 22 `22_neso_daily_interval_regimes.py` | Describes interval coverage across realised and forecast-available regimes. |
| 23 `23_audit_neso_embedded_forecasts.py` | Audits embedded wind and solar archives for ex-ante daily features. |
| 24 `24_neso_daily_cqr.py` | Runs the separate checkpointed conformalised-quantile-regression experiment. |
| 25 `25_neso_embedded_sensitivity.py` | Runs the separate embedded wind and solar feature sensitivity. |
| 26 `26_neso_embedded_sensitivity_comparison.py` | Compares embedded-feature sensitivity predictions on their matched sample. |
| 134 `134_neso_embedded_development_sensitivity.py` | Repeats the embedded wind and solar test strictly before the fixed daily holdout. The MAE reduction was not statistically significant, so the headline model does not use the features. |
| 135 `135_neso_daily_spike_failure_atlas.py` | Describes fixed daily spike-risk errors by pre-known bank-holiday, Christmas, Easter, DST, weekend and winter conditions. It is diagnostic only. |
| 136 `136_fetch_premier_league_fixture_times.py` | Fetches an exploratory realised-fixture dataset with source and hash audit. It is not a historic schedule-vintage source and cannot supply forecast-time features. |
| 137 `137_premier_league_fixture_spike_study.py` | Runs a descriptive proxy-spike study of fixture break windows against same-period, same-weekday controls. It is not a causal or feature-selection result. |
| 138 `138_build_event_registry.py` | Builds a settlement-period registry for deterministic England and Wales bank holidays and UK DST transitions. Football and broadcast records are excluded until their schedule provenance is verified. |
| 139 `139_calendar_event_warning_sensitivity.py` | Tests a fixed calendar-priority policy on development data only. It worsened spike ranking and recovered no extra spikes, so calendar events remain read-only context. |
| 140 `140_capture_wind_snapshot.py` | Captures timestamped prospective NESO operational-metered wind records for a future delivery day, with an immutable source manifest. |
| 141 `141_daily_model_challengers_development.py` | Compares Extra Trees and HistGradientBoosting with the daily XGBoost model on development data only. Extra Trees improved average error but did not improve high-cost days. |
| 142-143 | Capture and validate a prospective live h=48 wind, demand and margin context bundle. |
| 145 `145_fetch_historic_margin_h48.py` | Collects historic Elexon daily margin records using a stated h=48 cut-off. |
| 146-148 | Catalogue NESO and Elexon data candidates, then audit the historic timestamp and schema of high-priority Elexon sources. |
| 149 `149_fetch_daily_h48_context.py` | Collects daily demand, margin, surplus and availability records available at the h=48 cut-off, with a late-publication guard. |
| 150 `150_build_daily_h48_context_development.py` | Combines audited 2024 quarterly context pulls into a complete development-only table and fails on missing dates or late publications. |
| 151 `151_audit_settlement_period_h48_sources.py` | Tests DGWS, aggregate generation and LOLP/de-rated margin against the day-ahead timing rule. All three fail for h=48 and remain shorter-horizon candidates only. |
| 152 `152_audit_neso_operational_wind_history.py` | Confirms whether the NESO operational-wind feed retains historic forecast vintages. It is retained for prospective use only because the current datastore has no historic delivery rows. |
| 153 `153_daily_h48_context_development_sensitivity.py` | Tests the verified daily h=48 context family on 2024 development data only. The error reduction did not meet the pre-specified 5% DM threshold, so it does not alter the headline model. |
| 154 and 156-157 | INDGEN passes timing and 2024 Q1 date coverage, but contains only 8 to 10 settlement periods per day. It is excluded as an all-day input and retained only for a possible morning-period extension. |

### Constraint-flow and risk extensions

| Script | Purpose |
| --- | --- |
| 27 `27_neso_adaptive_ensemble.py` | Calibrates and evaluates the separate ex-ante adaptive ensemble. |
| 28 `28_neso_daily_spike_risk.py` | Evaluates daily spike alerts from saved point forecasts. |
| 29 `29_neso_daily_product_app.py` | Opens the local read-only NESO daily backtest viewer. |
| 30 `30_neso_daily_risk_labels.py` | Creates rolling ex-ante daily cost-risk labels. |
| 31 `31_neso_daily_risk_models.py` | Produces rolling top-decile daily-cost risk probabilities. |
| 32 `32_neso_daily_risk_evaluation.py` | Evaluates the probability backtest and calibration. |
| 33 `33_neso_daily_risk_evidence.py` | Records deterministic contribution evidence for daily risk forecasts. |
| 34 `34_neso_daily_risk_app.py` | Opens the local read-only daily-risk viewer. |
| 35 `35_neso_daily_risk_analysis.py` | Produces ranked-review, regime and extreme-day risk analyses. |
| 36 `36_audit_neso_constraint_flows.py` | Audits day-ahead constraint-flow snapshots before feature use. |
| 37 `37_build_neso_constraint_features.py` | Aggregates audited constraint-flow snapshots into daily features. |
| 38 `38_neso_constraint_sensitivity.py` | Runs the separate rolling constraint-flow sensitivity. |
| 39 `39_neso_constraint_sensitivity_comparison.py` | Compares matched constraint-flow sensitivity predictions. |
| 40 `40_neso_constraint_extreme_analysis.py` | Compares extreme-day errors and ranking performance on the matched sample. |
| 41 `41_neso_extension_summary.py` | Creates a sample-safe summary of NESO extension experiments. |
| 42 `42_neso_constraint_robustness.py` | Tests whether saved constraint-flow gains persist after selected exclusions. |
| 43 `43_plot_neso_constraint_sensitivity.py` | Produces the report-ready constraint-flow sensitivity figure. |

### Supporting diagnostics and portfolio extensions

| Script | Purpose |
| --- | --- |
| 44 `44_trading_backtest.py` | Produces an illustrative historical cost-spread backtest from saved h=48 forecasts. |
| 45 `45_risk_dashboard.py` | Exports a static historical aggregate-cost risk dashboard. |
| 46 `46_placebo_leakage_check.py` | Runs a single-split shuffled-label leakage sanity check. |
| 47 `47_shap_analysis.py` | Produces fixed-model h=48 XGBoost SHAP feature-importance outputs. |

## Portfolio extensions

The read-only, historical portfolio extensions in scripts 44 and 45 reuse saved dissertation artefacts. They do not retrain a model, pull live data, or make live trading or risk-management claims. Generated portfolio pages are kept outside the research repository.

The historical-cost dashboard is separate from the NESO daily spike-risk sequence. Do not combine their results or claims without a deliberate validation step.

## Licence

This repository is licensed under the MIT License. See `LICENSE`.
