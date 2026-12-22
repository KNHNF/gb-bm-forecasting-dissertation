"""Read-only audit of the holiday feature and archived prospective source payloads."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RAW = ROOT / 'data/external/school_holidays_raw.parquet'
HISTORY = ROOT / 'data/processed/clean_daily_development_features.parquet'
PREDICTIONS = ROOT / 'results/265_nested_predictions.parquet'


def local_and_total(frame):
    data = frame.drop_duplicates(['Local_Authority', 'Date'], keep='last').copy()
    data['weight'] = pd.to_numeric(data.Multiplier)
    data['weighted'] = data.weight * pd.to_numeric(data.School_Holiday)
    local = data[data.Local_Authority.ne('Total')]
    total = data[data.Local_Authority.eq('Total')]
    by_date = local.groupby('Date').agg(local_authorities=('Local_Authority', 'size'),
                                          local_weights=('weight', 'sum'), local_value=('weighted', 'sum'))
    return by_date.join(total.set_index('Date')[['weighted']].rename(columns={'weighted': 'published_total'}))


raw = pd.read_parquet(RAW)
raw['Date'] = pd.to_datetime(raw.Date).dt.normalize()
full = local_and_total(raw)
historical = pd.read_parquet(HISTORY, columns=['date', 'school_holiday_share'])
historical['date'] = pd.to_datetime(historical.date)
dates = pd.read_parquet(PREDICTIONS, columns=['date'])
dates['date'] = pd.to_datetime(dates.date)
matched = dates.merge(historical, on='date', validate='one_to_one').set_index('date').join(full)
assert len(matched) == 779 and matched.notna().all().all()
assert np.allclose(matched.school_holiday_share, matched.local_value + matched.published_total, rtol=0, atol=1e-8)
matched.to_csv(OUT / 'school_holiday_historical_audit.csv', index_label='date')

payload_dirs = [ROOT / 'data/raw/prospective_server_payloads', ROOT / 'data/raw/prospective_clean_source_payloads']
rows = []
for date in pd.date_range('2026-10-21', '2026-11-27'):
    day = str(date.date())
    for folder in payload_dirs:
        path = folder / day / 'school_holidays.raw'
        if not path.exists():
            continue
        body = path.read_bytes()
        response = json.loads(body)['result']
        records = pd.DataFrame(response['records'])
        records['Date'] = pd.to_datetime(records.Date).dt.normalize()
        records = records[records.Date.eq(date)].drop_duplicates(['Local_Authority', 'Date'], keep='last')
        weights = pd.to_numeric(records.Multiplier)
        values = weights * pd.to_numeric(records.School_Holiday)
        expected = full.loc[date]
        manifest_path = path.with_suffix('.manifest.json')
        recorded = json.loads(manifest_path.read_text(encoding='utf-8'))['sources'][0]
        assert hashlib.sha256(body).hexdigest() == recorded['raw_sha256']
        assert np.isclose(values.sum(), recorded['values']['school_holiday_share'])
        rows.append({
            'delivery_date': day, 'archived_copy': folder.name, 'returned_rows': len(response['records']),
            'reported_total_rows': response.get('total'), 'date_rows': len(records),
            'national_total_present': bool(records.Local_Authority.eq('Total').any()),
            'captured_value': values.sum(), 'complete_cached_authorities_excluding_total': int(expected.local_authorities),
            'cached_local_value': expected.local_value, 'cached_published_total': expected.published_total,
        })

live = pd.DataFrame(rows)
live.to_csv(OUT / 'school_holiday_archived_capture_audit.csv', index=False)
summary = {
    'matched_historical_days': len(matched),
    'historical_feature_above_one_days': int((matched.school_holiday_share > 1.000001).sum()),
    'historical_feature_max': float(matched.school_holiday_share.max()),
    'local_vs_total_max_absolute_difference': float((matched.local_value-matched.published_total).abs().max()),
    'archived_sample_dates': int(live.delivery_date.nunique()),
    'archived_copies': len(live),
    'truncated_copies': int((live.returned_rows < live.reported_total_rows).sum()),
    'copies_with_total_row': int(live.national_total_present.sum()),
    'date_rows_min': int(live.date_rows.min()), 'date_rows_max': int(live.date_rows.max()),
    'school_source_year_ranges': {year: [str(group.Date.min().date()), str(group.Date.max().date())]
                                  for year, group in raw.groupby('vintage_label')},
    'limitations': 'Archived payloads only; differences in capture identity or later calendar versions may exist. No model refit or score recomputation.',
    'raw_sha256': hashlib.sha256(RAW.read_bytes()).hexdigest(),
}
(OUT / 'school_holiday_audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
print(live[live.delivery_date.eq('2026-10-21')].to_string(index=False))
