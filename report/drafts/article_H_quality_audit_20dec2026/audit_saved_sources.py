"""Read-only provenance and completeness audit. Does not fit or score models."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RAW = ROOT / 'data/raw'
SAMPLE = pd.date_range('2026-10-21', '2026-11-27')
OFFICIAL = ROOT / 'report/drafts/scoring_inputs_14dec2026/forecasts'
LONDON = 'Europe/London'
EXPECTED_SOURCES = {'dgws', 'ndf', 'windfor_earliest', 'dc_4day', 'gas_sap', 'ic_trades', 'school_holidays'}


def parse_utc(series):
    return pd.to_datetime(series, utc=True, format='mixed')


def london_date(value):
    return pd.Timestamp(value).tz_localize(LONDON).tz_convert('UTC')


def expected_periods(day):
    return set(range(1, int((london_date(day + pd.Timedelta(days=1))-london_date(day)).total_seconds()/1800)+1))


def day_rows(frame, day, cutoff):
    frame = frame.copy()
    frame['published'] = parse_utc(frame.publishTime)
    return frame[pd.to_datetime(frame.settlementDate).dt.normalize().eq(day) & frame.published.lt(cutoff)]


def complete_set(frame, column, expected):
    ids = set(pd.to_numeric(frame[column], errors='raise').astype(int))
    return len(expected-ids), len(ids-expected)


def forecast_coverage(source, body, day, cutoff, values):
    frame = day_rows(pd.DataFrame(json.loads(body)), day, cutoff)
    expected = expected_periods(day)
    if source == 'dgws':
        frame['quantity'] = pd.to_numeric(frame.quantity, errors='coerce')
        selected = frame.sort_values('published').drop_duplicates(['settlementPeriod', 'psrType'], keep='last')
        result = {}
        for label, name in [('Solar', 'solar'), ('Wind Onshore', 'onshore'), ('Wind Offshore', 'offshore')]:
            rows = selected[selected.psrType.eq(label)]
            valid = rows[rows.quantity.between(0, 40000)]
            missing, extra = complete_set(valid, 'settlementPeriod', expected)
            result[f'{name}_valid_periods'] = valid.settlementPeriod.nunique()
            result[f'{name}_missing'] = missing
            result[f'{name}_extra'] = extra
        pivot = selected[selected.quantity.between(0, 40000)].pivot(index='settlementPeriod', columns='psrType', values='quantity')
        wind = pivot['Wind Onshore'] + pivot['Wind Offshore']
        result['dgws_summary_matches'] = all(np.isclose(actual, values[key]) for key, actual in {
            'da_solar_mean_mw': pivot.Solar.mean(), 'da_solar_peak_mw': pivot.Solar.max(),
            'da_wind_dgws_mean_mw': wind.mean(), 'da_wind_dgws_peak_mw': wind.max()}.items())
        return result
    latest = frame[frame.published.eq(frame.published.max())].drop_duplicates('settlementPeriod')
    latest = latest.assign(demand=pd.to_numeric(latest.demand, errors='coerce'))
    valid = latest[latest.demand.gt(0) & latest.demand.le(70000)]
    missing, extra = complete_set(valid, 'settlementPeriod', expected)
    checks = [np.isclose(valid.demand.mean(), values['ndf_mean_mw']),
              np.isclose(valid.demand.max(), values['ndf_peak_mw']),
              np.isclose(valid.demand.min(), values['ndf_min_mw'])]
    return {'ndf_valid_periods': valid.settlementPeriod.nunique(), 'ndf_missing': missing,
            'ndf_extra': extra, 'ndf_summary_matches': all(checks)}


def source_coverage(source, body, day, cutoff, item):
    values = item['values']
    if source in ('dgws', 'ndf'):
        return forecast_coverage(source, body, day, cutoff, values)
    if source == 'windfor_earliest':
        selected = day_rows(pd.DataFrame(json.loads(body)['data']), day, cutoff)
        valid = pd.to_numeric(selected.generation, errors='coerce')
        return {'wind_points': len(selected), 'wind_utc_midnight_points': int(parse_utc(selected.startTime).eq(pd.Timestamp(day).tz_localize('UTC')).sum()),
                'wind_invalid_points': int((~valid.between(0, 40000)).sum()),
                'wind_mean_matches': bool(np.isclose(valid.mean(), values['wind_da_earliest_mw']))}
    if source == 'gas_sap':
        frame = pd.read_csv(io.BytesIO(body))
        frame['gas_day'] = pd.to_datetime(frame['Applicable For'], format='%d/%m/%Y')
        frame['published'] = pd.to_datetime(frame['Applicable At'], format='%d/%m/%Y %H:%M:%S').dt.tz_localize(LONDON, ambiguous=False, nonexistent='shift_forward').dt.tz_convert('UTC')
        frame['value'] = pd.to_numeric(frame.Value, errors='coerce')
        first = frame.dropna(subset=['value']).sort_values('published', kind='stable').drop_duplicates('gas_day')
        best = first[(first.published < cutoff) & (first.gas_day < day)].sort_values('gas_day').iloc[-1]
        return {'gas_rows': len(frame), 'gas_lag_days': int((day-best.gas_day).days),
                'gas_first_value_matches': bool(np.isclose(best.value, values['sap_latest_p_kwh'])), 'gas_positive': bool(best.value>0)}
    if source == 'dc_4day':
        if body.startswith(b'{'):
            result = json.loads(body)['result']
            frame = pd.DataFrame(result['records']); total = result.get('total')
        else:
            frame = pd.read_csv(io.BytesIO(body)); total = None
        target = pd.to_datetime(frame.Forecast_Target_Date, format='mixed', dayfirst=True).dt.normalize()
        created = pd.to_datetime(frame.Forecast_Created, format='mixed', dayfirst=True).dt.normalize()
        ok = frame[target.eq(day) & created.lt(day)]
        selected = pd.DataFrame(item.get('selected_records', []))
        keys = [f'EFA_{i}' for i in range(1,7)]
        checks = []
        for _, record in selected.iterrows():
            key = str(record.Service_Type).replace('-','').lower()
            vals = pd.to_numeric(record[keys],errors='coerce')
            checks.extend([np.isclose(vals.sum(),values[f'dc_{key}_efa_sum']),np.isclose(vals.max(),values[f'dc_{key}_efa_max'])])
        return {'dc_rows': len(frame), 'dc_reported_total': total, 'dc_admissible_target_rows': len(ok),
                'dc_service_types': int(ok.Service_Type.nunique()), 'dc_selected_records': len(selected),
                'dc_selected_values_match': bool(checks and all(checks))}
    if source in ('ic_trades', 'school_holidays'):
        result = json.loads(body)['result']
        frame = pd.DataFrame(result['records'])
        out = {'api_rows': len(frame), 'api_reported_total': result.get('total')}
        if source == 'school_holidays':
            selected = frame[pd.to_datetime(frame.Date).dt.normalize().eq(day)]
            out.update({'school_date_rows': len(selected), 'school_has_total': bool(selected.Local_Authority.eq('Total').any())})
        else:
            start = parse_utc(frame['Start Time']).dt.tz_convert(LONDON).dt.tz_localize(None).dt.normalize()
            volume = pd.to_numeric(frame['Volume Required'], errors='coerce')
            rows = frame[start.eq(day-pd.Timedelta(days=1))]
            out.update({'ic_oldest_trade_day': str(start.min().date()), 'ic_latest_trade_day': str(start.max().date()),
                        'ic_previous_day_rows': len(rows), 'ic_selected_count': values['ic_trades_dm1_count'],
                        'ic_previous_day_invalid_volume': int(volume.loc[rows.index].isna().sum()),
                        'ic_previous_day_unknown_side': int((~rows['Buy Sell'].astype(str).str.lower().isin(['buy','sell'])).sum()),
                        'ic_duplicate_ids': int(frame['_id'].duplicated().sum()) if '_id' in frame else None})
        return out
    raise ValueError(source)


capture_rows = []
baseline_evidence = []
forecast_rows = []
for day in SAMPLE:
    date = str(day.date())
    cutoff = london_date(day)
    pair_path = OFFICIAL / f'271_prospective_baselines_{date}.json'
    baseline = json.loads(pair_path.read_text(encoding='utf-8'))
    forecast_path = OFFICIAL / f'244_prospective_clean_forecast_{date}.json'
    forecast_body = forecast_path.read_bytes()
    forecast = json.loads(forecast_body)
    forecast_hash = baseline['provenance']['candidate_forecast_sha256']
    arms = baseline['arms']
    forecast_rows.append({'delivery_date': date, 'forecast_before_cutoff': pd.Timestamp(forecast['forecast_created_at_utc'])<cutoff,
                          'baselines_before_cutoff': pd.Timestamp(baseline['created_at_utc'])<cutoff,
                          'candidate_hash_exact': hashlib.sha256(forecast_body).hexdigest()==forecast_hash,
                          'candidate_hash_lf': hashlib.sha256(forecast_body.replace(b'\r\n',b'\n')).hexdigest()==forecast_hash,
                          'training_rows': forecast['training_rows'], 'training_label_end': forecast['training_label_end'],
                          'B6_mean_matches': bool(np.isclose(arms['B6']['value'],0.5*(arms['B1']['value']+arms['B4']['value']))),
                          'fallback_arms': '|'.join(name for name,arm in arms.items() if arm['fallback'])})
    for folder in [RAW/'prospective_server_payloads'/date, RAW/'prospective_clean_source_payloads'/date]:
        if not folder.exists():
            continue
        for manifest in sorted(folder.glob('*.manifest.json')):
            info = json.loads(manifest.read_text(encoding='utf-8'))
            for item in info['sources']:
                path = folder/item['raw_file']
                row = {'delivery_date': date, 'copy': folder.parent.name, 'source': item['source'],
                       'manifest_exists': True, 'raw_exists': path.exists(), 'capture_before_cutoff': pd.Timestamp(info['captured_at_utc'])<cutoff,
                       'available_before_cutoff': pd.Timestamp(item['source_available_at_utc'])<cutoff,
                       'available_not_after_capture': pd.Timestamp(item['source_available_at_utc'])<=pd.Timestamp(info['captured_at_utc'])}
                if path.exists():
                    body = path.read_bytes()
                    row['hash_matches'] = hashlib.sha256(body).hexdigest()==item['raw_sha256']
                    row.update(source_coverage(item['source'], body, day, cutoff, item))
                capture_rows.append(row)

        inputs = baseline.get('inputs', {})
        for key in ['neso_feed', 'elexon_proxy_d3']:
            metadata = inputs.get(key, {})
            if 'file' not in metadata:
                continue
            file = folder/'baseline_inputs'/metadata['file']
            if not file.exists():
                continue
            body = file.read_bytes()
            exact = hashlib.sha256(body).hexdigest()==metadata['sha256']
            lf = hashlib.sha256(body.replace(b'\r\n',b'\n')).hexdigest()==metadata['sha256']
            matches = exact or lf
            row = {'delivery_date': date, 'copy': folder.parent.name, 'source': key, 'matches_official_input_hash': matches,
                   'exact_hash_match': exact, 'lf_normalized_hash_match': lf}
            if matches and key == 'neso_feed':
                used = baseline.get('b2_dates_used') or []
                data = pd.read_csv(io.BytesIO(body), usecols=['SETT_DATE','SETT_PERIOD','neso_total'])
                data['day'] = pd.to_datetime(data.SETT_DATE).dt.normalize()
                malformed = []
                for used_day in used:
                    d = pd.Timestamp(used_day); group = data[data.day.eq(d)]
                    expected = expected_periods(d)
                    if complete_set(group, 'SETT_PERIOD', expected)!=(0,0) or len(group)!=len(expected):
                        malformed.append(used_day)
                row.update({'b2_used_dates': len(used), 'b2_malformed_date_count': len(malformed), 'b2_malformed_dates': '|'.join(malformed)})
                if used and not arms['B2']['fallback']:
                    mean=data[data.day.isin(pd.to_datetime(used))].groupby('day').neso_total.sum().mean()
                    row['b2_value_matches_saved']=bool(np.isclose(mean,arms['B2']['value']))
            if matches and key == 'elexon_proxy_d3':
                record = json.loads(body); d = day-pd.Timedelta(days=3); expected = len(expected_periods(d))
                stamp = record.get('ebocf_max_created_utc')
                row.update({'b4_expected_periods': expected, 'b4_offer_periods': record['ebocf_offer_sp'], 'b4_bid_periods': record['ebocf_bid_sp'],
                            'b4_settlement_date_matches': str(d.date())==record['settlement_date'],
                            'b4_max_creation_before_cutoff': bool(stamp and pd.Timestamp(stamp)<cutoff)})
            baseline_evidence.append(row)

capture = pd.DataFrame(capture_rows)
baseline = pd.DataFrame(baseline_evidence)
capture.to_csv(OUT/'archived_source_checks.csv', index=False)
baseline.to_csv(OUT/'archived_baseline_source_checks.csv', index=False)
pd.DataFrame(forecast_rows).to_csv(OUT/'official_forecast_metadata_checks.csv',index=False)

dates = pd.read_parquet(ROOT/'results/265_nested_predictions.parquet', columns=['date'])
dates['date'] = pd.to_datetime(dates.date)
historical = []
for name, period_col in [('elexon_solar_wind_forecast','da_n_sp'), ('elexon_demand_forecast','ndf_n_sp')]:
    p = ROOT/'data/external'/f'{name}.parquet'
    table = pd.read_parquet(p, columns=['delivery_date',period_col,'n_quarantined','source_available_at_utc','cutoff_utc'])
    table['date'] = pd.to_datetime(table.delivery_date)
    rows = dates.merge(table,on='date',validate='one_to_one')
    assert len(rows)==779
    for row in rows.itertuples():
        count = int(getattr(row,period_col)); expected = len(expected_periods(row.date))
        historical.append({'source': name, 'date': str(row.date.date()), 'reported_period_count': count, 'expected_period_count': expected,
                           'quarantined_values': int(row.n_quarantined), 'availability_before_cutoff': row.source_available_at_utc<row.cutoff_utc})
hist = pd.DataFrame(historical)
hist.to_csv(OUT/'historical_period_count_checks.csv', index=False)

exact_rows = []
date_strings = dates.date.dt.strftime('%Y-%m-%d').tolist()
for name in ['elexon_solar_wind_forecast', 'elexon_demand_forecast']:
    raw = pd.read_parquet(ROOT/'data/external'/f'{name}_raw.parquet', filters=[('_fetch_day','in',date_strings)])
    raw = raw[raw.settlementDate.eq(raw._fetch_day)].copy()
    raw['day'] = pd.to_datetime(raw._fetch_day)
    raw['published'] = parse_utc(raw.publishTime)
    raw['cutoff'] = raw.day.dt.tz_localize(LONDON).dt.tz_convert('UTC')
    eligible = raw[raw.published.lt(raw.cutoff)]
    if name == 'elexon_solar_wind_forecast':
        selected = eligible.sort_values('published').drop_duplicates(['day','settlementPeriod','psrType'],keep='last')
        selected = selected[selected.quantity.between(0,40000)]
        groups = [(d, t, x) for (d,t),x in selected.groupby(['day','psrType'])]
    else:
        latest = eligible.groupby('day').published.transform('max')
        selected = eligible[eligible.published.eq(latest)].drop_duplicates(['day','settlementPeriod'])
        selected = selected[selected.demand.gt(0)&selected.demand.le(70000)]
        groups = [(d,'Demand',x) for d,x in selected.groupby('day')]
    for d, category, group in groups:
        missing, extra = complete_set(group, 'settlementPeriod', expected_periods(d))
        exact_rows.append({'source':name,'date':str(d.date()),'category':category,'valid_unique_periods':group.settlementPeriod.nunique(),
                           'missing_periods':missing,'extra_periods':extra,
                           'missing_period_ids':'|'.join(map(str,sorted(expected_periods(d)-set(group.settlementPeriod.astype(int)))))})
exact_history=pd.DataFrame(exact_rows)
exact_history.to_csv(OUT/'historical_exact_period_id_checks.csv',index=False)

print('Archived source rows:')
print(capture.groupby('source').agg(copies=('delivery_date','size'),dates=('delivery_date','nunique'),raw_files=('raw_exists','sum'),matched_hashes=('hash_matches','sum')).to_string())
for name, cols in [('dgws',['solar_missing','onshore_missing','offshore_missing','solar_extra','onshore_extra','offshore_extra']),('ndf',['ndf_missing','ndf_extra']),('windfor_earliest',['wind_points','wind_utc_midnight_points','wind_invalid_points']),('gas_sap',['gas_lag_days']),('dc_4day',['dc_service_types','dc_selected_records']),('ic_trades',['ic_previous_day_rows','ic_selected_count','ic_previous_day_invalid_volume','ic_previous_day_unknown_side','ic_duplicate_ids'])]:
    print(name, capture[capture.source.eq(name)][cols].agg(['min','max','sum']).to_string())
print('Baseline input copies matching official hashes:')
print(baseline.groupby(['source','matches_official_input_hash']).size().to_string())
print('Exact/normalized hash checks:')
print(baseline.groupby('source')[['exact_hash_match','lf_normalized_hash_match']].sum().to_string())
print('B2 malformed:', baseline[baseline.b2_malformed_date_count.fillna(0).gt(0)][['delivery_date','copy','b2_malformed_dates']].to_string(index=False))
print('Historical count deviations:')
print(hist[hist.reported_period_count.ne(hist.expected_period_count)].groupby('source').size().to_string())
print('Historical quarantined-value counts:', hist.groupby('source').quarantined_values.sum().to_dict())
print('Historical exact period deviations:')
print(exact_history[exact_history.missing_periods.ne(0)|exact_history.extra_periods.ne(0)].to_string(index=False))
