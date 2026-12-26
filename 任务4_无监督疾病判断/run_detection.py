#!/usr/bin/env python3
"""Fit normal-only anomaly detectors for the course Thyroid dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT.parent / 'DM_2026_Dataset' / 'thyroid'
COLUMNS = [f'feature_{i}' for i in range(1, 7)]
SEED = 2026
K = 15
ALPHA = 0.05
PRIMARY = 'knn'
METHOD_NAMES = {'center': 'Center distance', 'mahalanobis': 'Mahalanobis', 'knn': '15-NN'}


def read_table(path, columns):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader) != columns:
            raise ValueError(f'Unexpected columns in {path}')
        values = np.array([[float(cell) for cell in row] for row in reader])
    if values.ndim != 2 or values.shape[1] != len(columns) or not np.isfinite(values).all():
        raise ValueError(f'Expected complete numeric rows in {path}')
    return values


def knn_distance(query, reference):
    reference_norm = np.sum(reference ** 2, axis=1)
    scores = np.empty(len(query))
    for start in range(0, len(query), 256):
        block = query[start:start + 256]
        squared = np.sum(block ** 2, axis=1)[:, None] + reference_norm - 2 * (block @ reference.T)
        near = np.partition(squared, K - 1, axis=1)[:, :K]
        scores[start:start + len(block)] = np.sqrt(np.maximum(near, 0)).mean(axis=1)
    return scores


def score_models(reference, calibration, test):
    # Fit scaling and both global distance models on the normal reference rows only.
    lower, median, upper = np.quantile(reference, [0.25, 0.50, 0.75], axis=0)
    iqr = upper - lower
    backup_scale = reference.std(axis=0)
    scale = np.where(iqr > 0, iqr, np.where(backup_scale > 0, backup_scale, 1.0))
    z_ref = (reference - median) / scale
    z = (np.vstack([calibration, test]) - median) / scale
    covariance = np.cov(z_ref, rowvar=False)
    eigenvalues, axes = np.linalg.eigh(covariance)
    floor = max(float(eigenvalues.max()) * 1e-8, 1e-12)
    projected = (z - z_ref.mean(axis=0)) @ axes
    all_scores = {
        'center': np.linalg.norm(z, axis=1),
        'mahalanobis': np.sqrt(np.sum(projected ** 2 / np.maximum(eigenvalues, floor), axis=1)),
        'knn': knn_distance(z, z_ref),
    }
    return all_scores, {'median': median.tolist(), 'scale': scale.tolist()}


def calibration_p_values(scores, calibration):
    # Count calibration scores greater than or equal to the query score, including ties.
    count = len(calibration) - np.searchsorted(np.sort(calibration), scores, side='left')
    return (1 + count) / (len(calibration) + 1)


def evaluate(truth, scores, predicted):
    order = np.argsort(-scores, kind='stable')
    last = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(scores) - 1]
    tp_curve = np.cumsum(truth[order])[last]
    fp_curve = last + 1 - tp_curve
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if not positives or not negatives:
        raise ValueError('Test labels must include normal and disease samples')
    recall_curve = np.r_[0.0, tp_curve / positives]
    fpr = np.r_[0.0, fp_curve / negatives]
    precision_curve = np.r_[1.0, tp_curve / (last + 1)]
    tp = int(np.count_nonzero(predicted & (truth == 1)))
    fp = int(np.count_nonzero(predicted & (truth == 0)))
    fn, tn = positives - tp, negatives - fp
    result = {
        'auroc': float(np.trapezoid(recall_curve, fpr)),
        'average_precision': float(np.sum(np.diff(recall_curve) * precision_curve[1:])),
        'precision': tp / max(tp + fp, 1), 'recall': tp / positives,
        'specificity': tn / negatives, 'f1': 2 * tp / (2 * tp + fp + fn),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    }
    return result, ((fpr, recall_curve), (recall_curve, precision_curve))


def font(size):
    try:
        return ImageFont.truetype('Arial.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def plot_curves(curves, metrics, prevalence, path):
    canvas = Image.new('RGB', (1130, 520), 'white')
    draw = ImageDraw.Draw(canvas)
    ink = '#25344B'
    colors = ('#876444', '#54769C', '#137C6F')
    draw.text((32, 18), 'Thyroid anomaly detection on the test set', fill=ink, font=font(24))
    for panel, (title, x_label, y_label, metric) in enumerate((
        ('ROC curve', 'False positive rate', 'True positive rate', 'auroc'),
        ('Precision-recall curve', 'Recall', 'Precision', 'average_precision'),
    )):
        x0, y0, w, h = 66 + 558 * panel, 385, 462, 292
        draw.text((x0, 62), title, fill=ink, font=font(17))
        for i in range(6):
            x, y = x0 + i * w / 5, y0 - i * h / 5
            draw.line((x, y0 - h, x, y0), fill='#E3EAF1')
            draw.line((x0, y, x0 + w, y), fill='#E3EAF1')
            draw.text((x, y0 + 6), f'{i / 5:.1f}', anchor='mt', fill=ink, font=font(13))
            draw.text((x0 - 8, y), f'{i / 5:.1f}', anchor='rm', fill=ink, font=font(13))
        guide = ((x0, y0), (x0 + w, y0 - h)) if panel == 0 else ((x0, y0 - prevalence * h), (x0 + w, y0 - prevalence * h))
        draw.line(guide, fill='#A4ADB9')
        draw.text((x0 + w, 67), y_label, anchor='ra', fill=ink, font=font(13))
        draw.text((x0 + w / 2, y0 + 25), x_label, anchor='mt', fill=ink, font=font(14))
        for i, (name, color) in enumerate(zip(METHOD_NAMES, colors)):
            horizontal, vertical = curves[name][panel]
            points = list(zip(x0 + horizontal * w, y0 - vertical * h))
            if panel == 1:
                ends = np.column_stack([x0 + horizontal[1:] * w, y0 - vertical[1:] * h])
                corners = np.column_stack([x0 + horizontal[:-1] * w, y0 - vertical[1:] * h])
                points = [points[0], *map(tuple, np.stack([corners, ends], axis=1).reshape(-1, 2))]
            draw.line(points, fill=color, width=3)
            x = x0 + 151 * i
            draw.line((x, 458, x + 16, 458), fill=color, width=3)
            draw.text((x + 22, 458), f'{METHOD_NAMES[name]} {metrics[name][metric]:.3f}', anchor='lm', fill=ink, font=font(13))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=PROJECT)
    args = parser.parse_args()
    train = read_table(args.data_dir / 'train-set.csv', COLUMNS)
    test = read_table(args.data_dir / 'test-set.csv', [*COLUMNS, 'label'])
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(len(train))
    boundary = len(train) * 4 // 5
    reference_rows, calibration_rows = shuffled[:boundary], shuffled[boundary:]
    if len(reference_rows) < K or not len(calibration_rows):
        raise ValueError('Insufficient normal data for reference and calibration splits')
    all_scores, scaling = score_models(train[reference_rows], train[calibration_rows], test[:, :-1])
    # Lock all decisions using calibration scores before using disease labels.
    outputs = {}
    for name, scores in all_scores.items():
        calibration = scores[:len(calibration_rows)]
        test_scores = scores[len(calibration_rows):]
        p_values = calibration_p_values(test_scores, calibration)
        outputs[name] = (test_scores, p_values, p_values <= ALPHA)
    if not np.isin(test[:, -1], [0, 1]).all():
        raise ValueError('Expected binary evaluation labels')
    truth = test[:, -1].astype(int)
    metrics, curves = {}, {}
    for name, (scores, _, predicted) in outputs.items():
        metrics[name], curves[name] = evaluate(truth, scores, predicted)
    train_features = set(map(tuple, train))
    novel = np.array([tuple(row) not in train_features for row in test[:, :-1]])
    novel_metrics = {}
    if len(np.unique(truth[novel])) == 2:
        for name, (scores, _, predicted) in outputs.items():
            novel_metrics[name], _ = evaluate(truth[novel], scores[novel], predicted[novel])
    summary = {
        'reference_rows': len(reference_rows), 'calibration_rows': len(calibration_rows),
        'test_rows': len(test), 'test_disease_count': int(truth.sum()), 'test_normal_count': int((truth == 0).sum()),
        'test_disease_prevalence': float(truth.mean()), 'calibration_alpha': ALPHA,
        'seed': SEED, 'primary_model': PRIMARY, 'k': K, 'scaling': scaling,
        'training_exact_duplicate_feature_rows': len(train) - len(np.unique(train, axis=0)), 'models': metrics,
        'test_excluding_exact_training_feature_matches': {
            'excluded_normal': int(np.count_nonzero(~novel & (truth == 0))),
            'excluded_disease': int(np.count_nonzero(~novel & (truth == 1))),
            'remaining_rows': int(novel.sum()), 'models': novel_metrics,
        },
    }
    results, figures = args.output_dir / 'results', args.output_dir / 'figures'
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (results / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    split = {'reference_data_rows': sorted((reference_rows + 1).tolist()),
             'calibration_data_rows': sorted((calibration_rows + 1).tolist())}
    (results / 'split_manifest.json').write_text(json.dumps(split, indent=2) + '\n', encoding='utf-8')
    with (results / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['data_row', 'label', *(f'{method}_{field}' for method in outputs for field in ('score', 'p_value', 'prediction'))])
        for i, label in enumerate(truth):
            row = [i + 1, label]
            for scores, p_values, predicted in outputs.values():
                row.extend([f'{scores[i]:.12g}', f'{p_values[i]:.12g}', int(predicted[i])])
            writer.writerow(row)
    plot_curves(curves, metrics, summary['test_disease_prevalence'], figures / 'test_curves.png')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
