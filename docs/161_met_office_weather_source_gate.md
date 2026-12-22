# Met Office weather source gate

## Question

Can Met Office Weather DataHub provide an admissible historic h=48 weather
forecast feature across the dissertation's headline backtest period?

## Evidence checked on 13 October 2026

- Weather DataHub documents forecast APIs, model-run instances, issued run
  timing and API-key subscription requirements.
- Its documentation describes when new model runs become available. That is
  useful for prospective capture.
- The public material checked does not document a freely accessible immutable
  historical archive of forecast runs suitable for rebuilding the full
  2018-2026 backtest. The accessible observations service is only recent
  history, and reanalysis is not a forecast vintage.

## Decision

Do not use Met Office weather data in the retrospective headline h=48 model.
It cannot yet meet the provenance requirement of a retained historic issue
time, delivery time and full backtest coverage. This is not evidence that
weather is unimportant. It is a limit on what can be claimed from the current
data access.

## Permitted future use

1. Start a prospective capture process only if an API subscription is
   available. Store request time, model run time, validity time, location,
   fields, raw response and hash.
2. Use captured values only in a future fixed-cut-off live trial, separate
   from the historic backtest.
3. Reopen historic weather only if a provider supplies an archive with a
   documented retention policy and run-level timestamps covering the selected
   study period.

## Relationship to existing weather work

`docs/72_weather_forecast_vintage_audit.md` already ruled out Open-Meteo
previous runs as a full-period headline source. This additional check closes
the obvious UK operational alternative for the current retrospective study.
Realised ERA5 remains diagnostic only.
