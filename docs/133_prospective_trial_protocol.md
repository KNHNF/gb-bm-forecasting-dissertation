# Prospective trial protocol

## Purpose

The prospective trial records a fixed daily h=48 forecast and its two highest
spike-risk warnings. It is an audit trail for later evaluation, not a trading,
dispatch or control system.

## Frozen elements

- Point forecast: h=48 XGBoost with archived NESO daily wind forecast context.
- Spike warning: the p95 rolling historical definition and two highest-risk
  settlement periods per delivery date.
- No automatic correction is applied to the point forecast.
- No prediction interval is displayed until a separately tested interval meets
  its coverage criterion.

## Daily input

First capture context at or after 00:00 UTC at the start of delivery day D.
This creates
immutable payload files and one manifest with their SHA-256 hashes:

```powershell
venv\Scripts\python.exe src\142_capture_live_context.py --delivery-date YYYY-MM-DD
```

If a named forecast-weather service is available, pass a JSON metadata file
containing `source`, `model_run_utc` and `captured_at_utc`. Do not replace it
with realised weather. Validate the exact manifest, rather than selecting the
first matching file in a folder:

```powershell
venv\Scripts\python.exe src\143_validate_live_context_bundle.py --delivery-date YYYY-MM-DD --manifest data\raw\prospective_snapshots\live_context_YYYY-MM-DD_YYYYMMDDTHHMMSSZ.manifest.json
```

The OPMR payload is retained in the manifest as context. It is not a feature
of the frozen daily headline model because its retrospective value did not
generalise.

Then create the fixed forecast-input CSV with these fields:

Supply a CSV for exactly one delivery date with these fields:

```text
settlementDate,settlementPeriod,point_forecast_gbp,risk_probability,forecast_cutoff_utc,captured_at_utc,source_manifest_sha256,model_version
```

Run:

```powershell
venv\Scripts\python.exe src\133_prospective_trial_logger.py --input path\to\daily_forecast.csv
```

The logger derives exactly two alerts from risk rank, saves an append-only log
at `results/prospective_trial_log.csv`, and rejects a date that has already
been recorded. It does not fetch data, fit models, change thresholds, or send
instructions to an operator.

The input must now show when the snapshot was captured, the h=48 cut-off, a
hash of the source manifest and the frozen model version. The logger requires
the cut-off to be midnight UTC at the start of delivery day D. The h=48 name
refers to the 48 half-hour settlement periods being forecast. It permits capture at or after that cut-off only
when the retained source payload has already been filtered to the cut-off.
This prevents a retrospective file from being presented as a prospective trial
record.

## Later evaluation

After actual outcomes become available, compare logged forecasts with realised
proxy costs separately. Report forecast error and warning precision/recall.
Do not call differences in forecast error operational savings.
