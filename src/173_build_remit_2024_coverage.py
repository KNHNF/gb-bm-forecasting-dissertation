"""Build a two-hour-cut-off REMIT coverage table for a requested date range."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).parent.parent
RAW=ROOT/'data'/'raw'/'remit_publications'
INDEX=ROOT/'data'/'processed'/'remit_publication_index'
PRICES=ROOT/'data'/'raw'/'system_prices'/'2019-01-01_to_2026-06-29.csv'
spec=importlib.util.spec_from_file_location('remit',ROOT/'src'/'172_build_remit_cutoff_features.py')
remit=importlib.util.module_from_spec(spec); spec.loader.exec_module(remit)

def settlement_times(keys):
    rows=[]
    for date, group in keys.groupby('settlementDate'):
        start=pd.Timestamp(date).tz_localize('Europe/London')
        end=start+pd.DateOffset(days=1)
        times=pd.date_range(start,end,freq='30min',inclusive='left').tz_convert('UTC')
        for sp in group.settlementPeriod.astype(int): rows.append((pd.Timestamp(date),sp,times[sp-1]))
    return pd.DataFrame(rows,columns=['settlementDate','settlementPeriod','period_start_utc'])

def load_messages_for_range(end: str):
    """Use compact retained indexes when available, otherwise raw cache."""
    years = range(2019, pd.Timestamp(end).year + 1)
    paths = [INDEX / f'remit_publications_{year}.parquet' for year in years]
    if all(path.exists() for path in paths):
        return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)
    return remit.load_cached_messages()

def summaries_at_cutoff(periods, messages):
    """Aggregate active intervals without rescanning every notice each period.

    A version is usable from the first settlement-period cut-off at least two
    hours after publication, until a later equal-or-higher revision becomes
    usable. Its event interval is then intersected with that knowledge window.
    """
    grid = pd.DatetimeIndex(periods.period_start_utc)
    start, end = grid.min(), grid.max() + pd.Timedelta(minutes=30)
    last_cutoff = grid.max() - pd.Timedelta(hours=2)
    work = messages.loc[
        (messages.publishTime <= last_cutoff) & (messages.eventEndTime > start)
    ].copy()
    work = work.sort_values(['mrid', 'publishTime', 'revisionNumber'])
    work['revisionNumber'] = pd.to_numeric(work['revisionNumber'], errors='coerce')
    work = work.dropna(subset=['mrid', 'revisionNumber'])
    running_max = work.groupby('mrid')['revisionNumber'].cummax()
    work = work.loc[work['revisionNumber'].eq(running_max)].copy()
    work['known_from_utc'] = (work.publishTime + pd.Timedelta(hours=2)).dt.ceil('30min')
    work['known_until_utc'] = work.groupby('mrid')['known_from_utc'].shift(-1).fillna(end)
    work['interval_start_utc'] = work[['known_from_utc', 'eventStartTime']].max(axis=1).dt.floor('30min')
    work['interval_end_utc'] = work[['known_until_utc', 'eventEndTime']].min(axis=1).dt.ceil('30min')
    active = work.loc[
        work.eventStatus.eq('Active')
        & work.interval_start_utc.lt(work.interval_end_utc)
        & work.interval_end_utc.gt(start)
        & work.interval_start_utc.lt(end)
    ].copy()
    active['asset_key'] = active.assetId.fillna(active.mrid).astype(str)
    active['unavailable_mw'] = pd.to_numeric(active.unavailableCapacity, errors='coerce').fillna(0.0)
    active['normal_mw'] = pd.to_numeric(active.normalCapacity, errors='coerce')
    totals = {
        'active_notice_count': np.zeros(len(grid), dtype=np.int32),
        'active_asset_count': np.zeros(len(grid), dtype=np.int32),
        'same_asset_extra_notices': np.zeros(len(grid), dtype=np.int32),
        'unavailable_mw_capped': np.zeros(len(grid), dtype=float),
    }
    for _, asset in active.groupby('asset_key', sort=False):
        notice_change = np.zeros(len(grid) + 1, dtype=np.int32)
        mw_change = np.zeros(len(grid) + 1, dtype=float)
        normal = np.zeros(len(grid), dtype=float)
        for row in asset.itertuples(index=False):
            first = int(grid.searchsorted(max(row.interval_start_utc, start), side='left'))
            last = int(grid.searchsorted(min(row.interval_end_utc, end), side='left'))
            if first >= last:
                continue
            notice_change[first] += 1
            notice_change[last] -= 1
            mw_change[first] += row.unavailable_mw
            mw_change[last] -= row.unavailable_mw
            if pd.notna(row.normal_mw):
                normal[first:last] = np.maximum(normal[first:last], row.normal_mw)
        notices = np.cumsum(notice_change[:-1])
        unavailable = np.cumsum(mw_change[:-1])
        totals['active_notice_count'] += notices
        totals['active_asset_count'] += (notices > 0)
        totals['same_asset_extra_notices'] += np.maximum(notices - 1, 0)
        totals['unavailable_mw_capped'] += np.where(normal > 0, np.minimum(unavailable, normal), unavailable)
    out = periods[['settlementDate', 'settlementPeriod']].copy()
    out['cutoff_utc'] = grid - pd.Timedelta(hours=2)
    for name, values in totals.items():
        out[name] = values
    return out

def output_paths(start: str, end: str):
    label = f"{pd.Timestamp(start).year}_{pd.Timestamp(end).year}"
    return (
        ROOT/'data'/'processed'/f'remit_intraday_{label}_coverage.parquet',
        ROOT/'results'/f'173_remit_{label}_coverage_audit.csv',
    )

def main(start: str, end: str):
    prices=pd.read_csv(PRICES,usecols=['settlementDate','settlementPeriod'],parse_dates=['settlementDate'])
    start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
    keys=prices.loc[prices.settlementDate.between(start_date, end_date)].drop_duplicates().sort_values(['settlementDate','settlementPeriod'])
    if keys.empty:
        raise ValueError(f"No system-price settlement periods found from {start} to {end}.")
    periods=settlement_times(keys)
    messages=load_messages_for_range(end)
    for column in ['publishTime','eventStartTime','eventEndTime']:
        messages[column]=pd.to_datetime(messages[column],utc=True,errors='coerce',format='mixed')
    invalid_events=int(messages[['publishTime','eventStartTime','eventEndTime']].isna().any(axis=1).sum())
    messages=messages.dropna(subset=['publishTime','eventStartTime','eventEndTime']).copy()
    out_path, audit_path = output_paths(start, end)
    out=summaries_at_cutoff(periods, messages); out.to_parquet(out_path,index=False)
    pd.DataFrame([{'start': start, 'end': end, 'periods':len(out),'periods_with_notice':int(out.active_notice_count.gt(0).sum()),'mean_capped_unavailable_mw':out.unavailable_mw_capped.mean(),'max_capped_unavailable_mw':out.unavailable_mw_capped.max(),'invalid_event_records_excluded':invalid_events}]).to_csv(audit_path,index=False)
    print(pd.read_csv(audit_path).to_string(index=False))

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='2024-01-01')
    parser.add_argument('--end', default='2024-12-31')
    args = parser.parse_args()
    main(args.start, args.end)
