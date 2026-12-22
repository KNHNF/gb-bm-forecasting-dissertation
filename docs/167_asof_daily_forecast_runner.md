# As-of daily forecast runner

`src/167_build_asof_daily_forecast.py` creates one immutable h=48 daily
forecast from a validated live-context bundle.

The runner fits the fixed daily XGBoost specification on the most recent 730
complete historical rows. It uses only targets strictly before delivery date
`D`. It requires realised daily cost on both `D-1` and `D-7`, because those
are the two lag inputs. It rejects a stale history table rather than filling a
missing lag or creating a forecast from information that would not have been
available at the cut-off.

The output records the context-manifest hash, historical-table hash, feature
values, fixed model version and UTC creation time. It refuses to overwrite an
existing forecast for the same delivery date.

The runner does not calculate savings, dispatch decisions, or an operator
instruction. It is a prospective daily forecast artefact only.

## Current entry condition

On 14 October 2026, the latest complete row in
`data/processed/neso_daily_features.parquet` was 23 April 2026. A forecast
for a later delivery date is therefore expected to stop with a stale-history
error. Before the first prospective daily forecast, the project needs an
audited update route for realised daily balancing cost and for the historic
ex-ante wind fields up to the preceding delivery day. A live context snapshot
alone cannot fill those lagged historical inputs.
