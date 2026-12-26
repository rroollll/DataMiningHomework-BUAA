#!/usr/bin/env python3
"""Predict one 10-minute CO2 step from the preceding 12 weather observations."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT.parent / 'DM_2026_Dataset' / 'weather.csv'
TARGET = 'CO2 (ppm)'
LOOKBACK = 12
STEP = np.timedelta64(10, 'm')
ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)


def read_weather(path):
    records = {}
    duplicates = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        _, *columns = next(reader)
        if len(columns) != 21 or len(set(columns)) != 21 or TARGET not in columns:
            raise ValueError('Expected 21 distinct weather indicators including CO2')
        for time, *fields in reader:
            stamp = datetime.strptime(time, '%Y/%m/%d %H:%M')
            values = tuple(float(field) if field.strip() else np.nan for field in fields)
            if len(values) != len(columns):
                raise ValueError(f'Wrong field count at {time}')
            if stamp in records:
                if not np.array_equal(records[stamp], values, equal_nan=True):
                    raise ValueError(f'Conflicting duplicate at {time}')
                duplicates += 1
            else:
                records[stamp] = values
    ordered = sorted(records)
    timestamps = np.asarray(ordered, dtype='datetime64[m]')
    values = np.asarray([records[stamp] for stamp in ordered])
    missing = (values == -9999) | ~np.isfinite(values)
    values[missing] = np.nan
    gaps = np.flatnonzero(np.diff(timestamps) != STEP)
    audit = {
        'raw_rows': len(values) + duplicates,
        'unique_rows': len(values),
        'duplicate_rows_removed': duplicates,
        'missing_by_indicator': {name: int(n) for name, n in zip(columns, missing.sum(axis=0)) if n},
        'gaps': [{'before': str(timestamps[i]), 'after': str(timestamps[i + 1]),
                  'minutes': int((timestamps[i + 1] - timestamps[i]) / np.timedelta64(1, 'm'))} for i in gaps],
    }
    return timestamps, values, columns, audit


def make_windows(timestamps, values, co2):
    targets = np.arange(LOOKBACK, len(values))
    history = targets[:, None] - np.arange(LOOKBACK, 0, -1)
    contiguous = (np.diff(timestamps) == STEP)[history].all(axis=1)
    complete = np.isfinite(values).all(axis=1)[history].all(axis=1) & np.isfinite(values[targets, co2])
    keep = contiguous & complete
    audit = {'candidate_windows': len(targets), 'discarded_gap': int((~contiguous).sum()),
             'discarded_missing_after_gap_filter': int((contiguous & ~complete).sum()),
             'kept_windows': int(keep.sum())}
    return history[keep], targets[keep], audit


def standardize(values, center, scale):
    return (values - center) / np.where(scale > 1e-10, scale, 1.0)


def feature_sets(windows, co2):
    flattened = windows.reshape(len(windows), -1)
    bounded = np.clip(windows, -8, 8)
    latest = bounded[:, -1, :]
    recent_co2_change = latest[:, co2] - bounded[:, -2, co2]
    return {
        'co2_ridge': windows[:, :, co2],
        'weather_ridge': flattened,
        'nonlinear_weather_ridge': np.column_stack([
            flattened, bounded.reshape(len(windows), -1) ** 2,
            latest * latest[:, co2, None], latest * recent_co2_change[:, None],
        ]),
    }


def measures(actual, predicted):
    error = predicted - actual
    mse = np.mean(error ** 2)
    variance = actual.var()
    return {'mae_ppm': float(np.abs(error).mean()), 'rmse_ppm': float(np.sqrt(mse)),
            'r2': float(1 - mse / variance) if variance > 0 else None, 'bias_ppm': float(error.mean())}


def fit_ridge(raw, actual, last_co2, train, validation):
    design = standardize(raw, raw[train].mean(axis=0), raw[train].std(axis=0))
    x = design[train]
    change = actual[train] - last_co2[train]
    intercept = change.mean()
    gram = x.T @ x / len(x)
    target = x.T @ (change - intercept) / len(x)
    spectrum, axes = np.linalg.eigh(gram)
    projected = axes.T @ target
    errors, candidates = {}, {}
    for alpha in ALPHAS:
        coefficients = axes @ (projected / (np.maximum(spectrum, 0) + alpha))
        candidates[alpha] = last_co2 + intercept + design @ coefficients
        errors[alpha] = measures(actual[validation], candidates[alpha][validation])['rmse_ppm']
    alpha = min(errors, key=errors.get)
    return candidates[alpha], {'alpha': alpha, 'feature_dimension': raw.shape[1], 'validation_rmse_by_alpha': errors}


def font(size):
    try:
        return ImageFont.truetype('Arial.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def save_plot(times, actual, baseline, prediction, method, path):
    hours = (times - times[0]) / np.timedelta64(1, 'h')
    keep = hours < 72
    hours = hours[keep]
    series = [values[keep] for values in (actual, baseline, prediction)]
    labels = ('Observed', 'Persistence', method.replace('_', ' '))
    colors = ('#1a2b43', '#b64c15', '#187998')
    canvas = Image.new('RGB', (1100, 530), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((35, 18), 'One-step CO2 forecast', font=font(25), fill=colors[0])
    draw.text((37, 58), f'First 72 hours of test targets from {times[0]}', font=font(16), fill=colors[0])
    left, right, top, bottom = 80, 1060, 113, 425
    low = 10 * np.floor(min(values.min() for values in series) / 10)
    high = max(low + 10, 10 * np.ceil(max(values.max() for values in series) / 10))
    draw.text((left, top - 23), 'CO2 (ppm)', font=font(14), fill=colors[0])
    for tick in np.linspace(low, high, 6):
        y = bottom - (tick - low) / (high - low) * (bottom - top)
        draw.line((left, y, right, y), fill='#e0e7ef')
        draw.text((left - 9, y), f'{tick:.0f}', anchor='rm', font=font(14), fill=colors[0])
    for tick in range(0, 73, 12):
        x = left + tick / 72 * (right - left)
        draw.line((x, top, x, bottom), fill='#e0e7ef')
        draw.text((x, bottom + 8), f'{tick} h', anchor='mt', font=font(14), fill=colors[0])
    breaks = np.flatnonzero(np.diff(times[keep]) != STEP) + 1
    for values, label, color, legend_x in zip(series, labels, colors, (85, 225, 395)):
        x = left + hours / 72 * (right - left)
        y = bottom - (values - low) / (high - low) * (bottom - top)
        for group in np.split(np.column_stack([x, y]), breaks):
            if len(group) >= 2:
                draw.line([tuple(point) for point in group], fill=color, width=2)
        draw.line((legend_x, 482, legend_x + 24, 482), fill=color, width=3)
        draw.text((legend_x + 30, 482), label, anchor='lm', font=font(16), fill=colors[0])
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=PROJECT)
    args = parser.parse_args()
    times, values, columns, audit = read_weather(args.data)
    co2 = columns.index(TARGET)
    history, targets, window_audit = make_windows(times, values, co2)
    train_end, val_end = len(values) * 70 // 100, len(values) * 85 // 100
    splits = {'train': targets < train_end, 'validation': (targets >= train_end) & (targets < val_end),
              'test': targets >= val_end}
    train, validation, test = splits.values()
    if not all(mask.any() for mask in splits.values()):
        raise ValueError('Each chronological split needs a complete window')
    train_values = values[:train_end]
    windows = standardize(values[history], np.nanmean(train_values, axis=0), np.nanstd(train_values, axis=0))
    actual = values[targets, co2]
    last_co2 = values[history[:, -1], co2]
    predictions, details = {'persistence': last_co2}, {'persistence': {}}
    for method, features in feature_sets(windows, co2).items():
        predictions[method], details[method] = fit_ridge(features, actual, last_co2, train, validation)
    for method, prediction in predictions.items():
        details[method]['validation'] = measures(actual[validation], prediction[validation])
    # The primary model must use all 21 weather indicators as specified in the assignment.
    selected = min(('weather_ridge', 'nonlinear_weather_ridge'), key=lambda method: details[method]['validation']['rmse_ppm'])
    for method, prediction in predictions.items():
        details[method]['test'] = measures(actual[test], prediction[test])
    changes = np.abs(actual - last_co2)
    threshold = float(np.quantile(changes[train], 0.90))
    rapid = test & (changes >= threshold)
    base = details['persistence']['test']['rmse_ppm']
    summary = {
        'preprocessing': audit | window_audit, 'indicators': len(columns), 'lookback': LOOKBACK,
        'splits': {name: {'windows': int(mask.sum()), 'first_target': str(times[targets[mask][0]]),
                          'last_target': str(times[targets[mask][-1]])} for name, mask in splits.items()},
        'selected_full_weather_model': selected, 'methods': details,
        'test_rmse_improvement_over_persistence_pct': float(100 * (1 - details[selected]['test']['rmse_ppm'] / base)) if base else None,
        'rapid_change_test': {'threshold_from_training_p90_ppm': threshold, 'windows': int(rapid.sum()),
                              'persistence': measures(actual[rapid], last_co2[rapid]) if rapid.any() else None,
                              'selected': measures(actual[rapid], predictions[selected][rapid]) if rapid.any() else None},
    }
    results, figures = args.output_dir / 'results', args.output_dir / 'figures'
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (results / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (results / 'test_forecasts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['forecast_origin', 'target_time', 'actual_co2_ppm', *predictions])
        for index in np.flatnonzero(test):
            writer.writerow([times[history[index, -1]], times[targets[index]], f'{actual[index]:.9f}',
                             *(f'{forecast[index]:.9f}' for forecast in predictions.values())])
    save_plot(times[targets[test]], actual[test], last_co2[test], predictions[selected][test], selected, figures / 'test_forecast.png')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
