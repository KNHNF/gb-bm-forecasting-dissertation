"""Descriptive EDA on the 779 saved historical comparison dates only."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
FEATURE_FILE = ROOT / 'data/processed/clean_daily_development_features.parquet'
DATE_FILE = ROOT / 'results/265_nested_predictions.parquet'
MODEL_FILE = ROOT / 'src/244_write_prospective_clean_forecast.py'
TARGET = 'neso_daily_cost_gbp'

FEATURE_NAMES = [
    'Weekday', 'Weekday sin', 'Weekday cos', 'Month sin', 'Month cos',
    'School holiday', 'Early wind', 'Solar mean', 'Solar peak', 'Wind mean',
    'Wind peak', 'Demand mean', 'Demand peak', 'Demand min', 'DC high sum',
    'DC low sum', 'DC high max', 'DC low max', 'IC trade count', 'IC buy MW',
    'IC sell MW', 'Gas SAP', 'Daily cost',
]


def load_matched():
    module = ast.parse(MODEL_FILE.read_text(encoding='utf-8'))
    features = next(ast.literal_eval(node.value) for node in module.body
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FEATURES' for t in node.targets))
    assert len(features) == 22 and len(set(features)) == 22
    columns = features + [TARGET]
    history = pd.read_parquet(FEATURE_FILE, columns=['date', 'is_wider_complete', *columns])
    dates = pd.read_parquet(DATE_FILE, columns=['date', 'actual_gbp'])
    history['date'] = pd.to_datetime(history.date).dt.normalize()
    dates['date'] = pd.to_datetime(dates.date).dt.normalize()
    matched = dates.merge(history, on='date', validate='one_to_one').sort_values('date')
    assert len(matched) == len(dates) == 779
    assert matched.date.min() == pd.Timestamp('2023-07-02')
    assert matched.date.max() == pd.Timestamp('2025-09-27')
    assert matched.is_wider_complete.all() and matched[columns].notna().all().all()
    assert np.isfinite(matched[columns]).all().all()
    assert np.allclose(matched[TARGET], matched.actual_gbp, rtol=0, atol=0.01)
    return matched.set_index('date')[columns], columns


def raw_overview(matched):
    calendar = matched.reindex(pd.date_range(matched.index.min(), matched.index.max()))
    fig, axes = plt.subplots(5, 5, figsize=(15, 10), layout='constrained')
    for i, (column, name) in enumerate(zip(matched.columns, FEATURE_NAMES)):
        ax = axes.flat[i]
        y = calendar[column] / 1e6 if column == TARGET else calendar[column]
        ax.plot(calendar.index, y, color='#087d83', linewidth=.55)
        ax.set_title(name + (' (GBP m)' if column == TARGET else ''), fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
        ax.grid(alpha=.18)
    for ax in axes.flat[len(FEATURE_NAMES):]:
        ax.axis('off')
    fig.suptitle('Matched development inputs and daily cost | 779 dates, Jul 2023 to Sep 2025', fontsize=15)
    fig.savefig(OUT / 'raw_development_series.png', dpi=180)
    plt.close(fig)


def heatmap(matrix, method):
    fig, ax = plt.subplots(figsize=(12.2, 10.6), layout='constrained')
    values = matrix.to_numpy()
    plot = ax.imshow(values, vmin=-1, vmax=1, cmap='RdBu_r', interpolation='nearest')
    ax.set_xticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=55, ha='right', fontsize=9)
    ax.set_yticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=9)
    ax.set_xticks(np.arange(-.5, len(FEATURE_NAMES), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(FEATURE_NAMES), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.3)
    ax.tick_params(which='minor', bottom=False, left=False)
    for row, col in np.ndindex(values.shape):
        val = values[row, col]
        ax.text(col, row, f'{val:.2f}', ha='center', va='center', fontsize=7.5,
                color='white' if abs(val) >= .65 else '#14283c')
    ax.axhline(21.5, color='#14283c', linewidth=1.8)
    ax.axvline(21.5, color='#14283c', linewidth=1.8)
    fig.colorbar(plot, ax=ax, shrink=.75, label='Correlation coefficient')
    ax.set_title(f'{method.title()} correlation | final 22 inputs and observed cost\n779 matched historical dates; descriptive, post-hoc', fontsize=14, pad=16)
    fig.savefig(OUT / f'{method}_correlation.png', dpi=220)
    plt.close(fig)


def calculate(matched, columns):
    matrices = {method: matched.corr(method=method) for method in ('pearson', 'spearman')}
    for method, matrix in matrices.items():
        assert matrix.shape == (23, 23)
        assert np.isfinite(matrix).all().all()
        assert np.allclose(matrix, matrix.T) and np.allclose(np.diag(matrix), 1)
        matrix.to_csv(OUT / f'{method}_correlation.csv', float_format='%.10f')
        heatmap(matrix, method)

    target = pd.DataFrame({method: matrix[TARGET].drop(TARGET) for method, matrix in matrices.items()})
    target.insert(0, 'label', FEATURE_NAMES[:-1])
    target.to_csv(OUT / 'target_correlations.csv', float_format='%.10f', index_label='feature')

    manifest = {
        'scope': 'Descriptive post-hoc EDA, 779 matched development dates; no model selection or formal evaluation',
        'n_days': len(matched), 'start': str(matched.index.min().date()), 'end': str(matched.index.max().date()),
        'features': columns[:-1], 'target': TARGET, 'missing_values': int(matched.isna().sum().sum()),
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (FEATURE_FILE, DATE_FILE, MODEL_FILE)},
        'methods': ['pearson', 'spearman'], 'labels': dict(zip(columns, FEATURE_NAMES)),
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(target.sort_values('pearson', key=lambda x: x.abs(), ascending=False).to_string())
    print('Largest off-diagonal feature pairs:')
    for method, matrix in matrices.items():
        features = matrix.iloc[:-1, :-1]
        upper = features.where(np.triu(np.ones(features.shape, dtype=bool), k=1)).stack()
        print(method, upper.loc[upper.abs().sort_values(ascending=False).head(6).index].to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-only', action='store_true')
    args = parser.parse_args()
    data, cols = load_matched()
    if args.raw_only:
        raw_overview(data)
        print(f'Raw coverage: {len(data)} dates; {len(cols)-1} features; {data.index.min()} to {data.index.max()}')
    else:
        calculate(data, cols)
