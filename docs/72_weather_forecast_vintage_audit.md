# Historic weather-forecast-vintage audit

Date: 2026-09-16. Live probe of the Open-Meteo Previous Runs API
(`previous-runs-api.open-meteo.com`), the candidate named in
`docs/70_data_acquisition_register.md` as the first source to check before
deciding whether a fixed nationwide weather-forecast feature set is
justified.

## Method

Single-point hourly queries against `temperature_2m_previous_day1` for a
representative GB inland coordinate (52.5, -1.5), checked for non-null values
at several dates. No download, no file written except this note.

## Result

| Date probed | Forecast-vintage data present |
| --- | --- |
| 2019-06-01 | No |
| 2022-01-01 | No |
| 2023-01-01 | No |
| 2024-01-01 | No |
| 2024-02-01 | No |
| 2024-03-01 | Yes |
| 2024-03-15 | Yes |
| 2024-06-01 | Yes |
| 2025-01-01 to 2025-12-01 (spot checks) | Yes |
| 2026-09-01 | Yes |

The archive starts between 2024-02-01 and 2024-03-01. Nothing is available
before that, confirmed live, not assumed from documentation.

## Verdict: not pursued for now

The dissertation feature table spans 2019-01-02 to 2026-06-29 (~7.5 years).
An Open-Meteo-sourced weather-forecast-vintage feature would only cover the
final ~2.5 years of that span, roughly a third of the sample. That rules it
out as a headline h=48 feature (the rolling-window evaluation needs
coverage across the full sample, not a recent slice) and makes it marginal
even as a broad sensitivity feature, on coverage grounds alone, before any
question of GB-wide spatial aggregation (a single lat/lon point is not a
national demand-weighted average, which would need its own aggregation
methodology).

Not ruled out permanently: a short, explicitly-scoped recent-period
sensitivity (e.g. the last 18-24 months only) could still use this archive
honestly, if a specific reason ever calls for it. Not started, not needed
for the current headline pipeline.

## Alternative named in the register

The Met Office Planetary Computer archive was noted as a shorter-coverage
alternative; given Open-Meteo's own coverage is already the binding
constraint here, checking a shorter-coverage alternative was not pursued
either.

## Decision

No feature built. No data downloaded. This closes the register's "first
audit a small sample" instruction with a negative result, which is itself
useful: it stops future time being spent on this route without re-probing.
