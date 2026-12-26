#!/usr/bin/env python3
"""Train and evaluate image-level defect detectors using NumPy and Pillow."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT.parent / 'DM_2026_Dataset' / 'Image_Anomaly_Detection'
CATEGORIES = ('hazelnut', 'zipper')
SCALES = (16, 32)
SEED = 2026
IMAGE_SIZE = 160
METHODS = ('global_knn', 'local_knn', 'global_logistic', 'hybrid_logistic')


@dataclass
class ImageFeatures:
    global_vector: np.ndarray
    patches: list[np.ndarray]
    locations: list[np.ndarray]


def describe(path: Path, category: str) -> ImageFeatures:
    with Image.open(path) as source:
        resized = source.convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    rgb = np.asarray(resized, dtype=np.float32) / 255.0
    red, green, blue = np.moveaxis(rgb, -1, 0)
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    dy, dx = np.gradient(gray)
    laplacian = np.abs(np.gradient(dx, axis=1) + np.gradient(dy, axis=0))
    foreground = red - blue > 0.045 if category == 'hazelnut' else gray < 0.65
    channels = np.stack([gray, red - blue, green - blue, np.abs(dx), np.abs(dy), laplacian], axis=-1)

    foreground_values = channels[foreground]
    if not len(foreground_values):
        raise ValueError(f'Empty foreground in {path}')
    global_stats = [np.percentile(foreground_values, [10, 50, 90, 98], axis=0).ravel()]
    for row in np.array_split(channels, 4, axis=0):
        for region in np.array_split(row, 4, axis=1):
            global_stats.extend([region.mean(axis=(0, 1)), region.std(axis=(0, 1))])

    patch_vectors, patch_positions = [], []
    for size in SCALES:
        step = size // 2
        grid = IMAGE_SIZE // step
        cells = channels.reshape(grid, step, grid, step, -1)
        statistics = np.concatenate([cells.mean(axis=(1, 3)), cells.std(axis=(1, 3))], axis=-1)
        mask = foreground.reshape(grid, step, grid, step).mean(axis=(1, 3))
        coverage = (mask[:-1, :-1] + mask[1:, :-1] + mask[:-1, 1:] + mask[1:, 1:]) / 4
        valid = coverage >= 0.88
        if not valid.any():
            raise ValueError(f'No foreground patches at size {size} in {path}')
        descriptors = np.concatenate([
            statistics[:-1, :-1], statistics[:-1, 1:],
            statistics[1:, :-1], statistics[1:, 1:],
        ], axis=-1)
        rows, cols = np.nonzero(valid)
        locations = (np.column_stack([rows, cols]) + 1) / grid
        patch_vectors.append(descriptors[valid])
        patch_positions.append(locations)
    return ImageFeatures(np.concatenate(global_stats).astype(np.float32), patch_vectors, patch_positions)


def normalization(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return values.mean(axis=0), np.maximum(values.std(axis=0), 1e-4)


def nearest_mean(query: np.ndarray, bank: np.ndarray, k: int) -> np.ndarray:
    result = np.empty(len(query), dtype=np.float32)
    bank_norm = np.sum(bank * bank, axis=1)
    for start in range(0, len(query), 512):
        block = query[start:start + 512]
        squared = np.sum(block * block, axis=1)[:, None] + bank_norm - 2 * (block @ bank.T)
        closest = np.partition(squared, k - 1, axis=1)[:, :k]
        result[start:start + len(block)] = np.sqrt(np.maximum(closest, 0)).mean(axis=1)
    return result


def patch_groups(positions: np.ndarray, category: str) -> np.ndarray:
    if category == 'zipper':
        return np.floor(positions[:, 1] * 10).astype(int)
    radius = np.linalg.norm(positions - 0.5, axis=1)
    return np.digitize(radius, [0.16, 0.30])


def local_features(reference: list[ImageFeatures], images: list[ImageFeatures], category: str) -> np.ndarray:
    summaries = [[] for _ in images]
    rng = np.random.default_rng(SEED)
    for scale in range(len(SCALES)):
        reference_vectors = np.vstack([item.patches[scale] for item in reference])
        reference_positions = np.vstack([item.locations[scale] for item in reference])
        center, spread = normalization(reference_vectors)
        ref = (reference_vectors - center) / spread
        ref_groups = patch_groups(reference_positions, category)
        query = (np.vstack([item.patches[scale] for item in images]) - center) / spread
        query_groups = patch_groups(np.vstack([item.locations[scale] for item in images]), category)
        distances = np.empty(len(query), dtype=np.float32)
        for group in np.unique(query_groups):
            compatible = np.flatnonzero(ref_groups == group)
            if len(compatible) < 3:
                compatible = np.flatnonzero(np.abs(ref_groups - group) <= 1)
            if len(compatible) < 3:
                compatible = np.arange(len(ref))
            if len(compatible) > 1600:
                compatible = rng.choice(compatible, size=1600, replace=False)
            chosen = query_groups == group
            distances[chosen] = nearest_mean(query[chosen], ref[compatible], 3)
        offset = 0
        for i, item in enumerate(images):
            count = len(item.patches[scale])
            scores = distances[offset:offset + count]
            offset += count
            top_n = max(1, int(np.ceil(0.05 * count)))
            top_tail = np.partition(scores, count - top_n)[-top_n:]
            summaries[i].extend([*np.percentile(scores, [50, 80, 95]), top_tail.mean(), scores.max()])
    return np.asarray(summaries, dtype=np.float32)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))


def logistic_scores(train: np.ndarray, labels: np.ndarray, query: np.ndarray) -> np.ndarray:
    center, spread = normalization(train)
    train = np.clip((train - center) / spread, -8, 8).astype(np.float64)
    query = np.clip((query - center) / spread, -8, 8).astype(np.float64)
    # Class-balanced loss and L2 regularization of the slope only.
    weights = np.where(labels == 1, 0.5 / labels.sum(), 0.5 / (len(labels) - labels.sum()))
    penalty = 0.1
    lipschitz = 0.25 * (np.sum(weights * np.sum(train * train, axis=1)) + 1) + penalty
    step = 1.0 / lipschitz
    coefficients = np.zeros(train.shape[1])
    intercept = 0.0
    for _ in range(1500):
        residual = weights * (sigmoid(train @ coefficients + intercept) - labels)
        coefficients -= step * (train.T @ residual + penalty * coefficients)
        intercept -= step * residual.sum()
    return sigmoid(query @ coefficients + intercept)


def ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    positive, negative = scores[labels == 1], scores[labels == 0]
    comparisons = positive[:, None] - negative[None, :]
    roc_auc = float(np.mean((comparisons > 0) + 0.5 * (comparisons == 0)))
    order = np.argsort(-scores, kind='stable')
    last_at_score = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order) - 1]
    true_pos = np.cumsum(labels[order])[last_at_score]
    false_pos = last_at_score + 1 - true_pos
    recall = true_pos / len(positive)
    precision = true_pos / (last_at_score + 1)
    average_precision = float(np.sum(np.diff(np.r_[0, recall]) * precision))
    return {'auroc': roc_auc, 'average_precision': average_precision}, np.r_[0, false_pos / len(negative)], np.r_[0, recall]


def detection_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tp = int(np.count_nonzero(predicted & (labels == 1)))
    fp = int(np.count_nonzero(predicted & (labels == 0)))
    fn = int(np.count_nonzero(~predicted & (labels == 1)))
    tn = int(np.count_nonzero(~predicted & (labels == 0)))
    return {
        'precision': tp / max(tp + fp, 1), 'recall': tp / (tp + fn),
        'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'accuracy': (tp + tn) / len(labels),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    }


def validation_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    def threshold_key(threshold: float) -> tuple[float, float, float]:
        measured = detection_metrics(labels, scores, threshold)
        return measured['f1'], measured['recall'], float(threshold)

    return float(max(np.unique(scores), key=threshold_key))


def split_paths(data: Path, category: str) -> tuple[list[Path], list[Path], list[Path], list[Path], list[Path]]:
    rng = np.random.default_rng(SEED)
    good = sorted((data / category / 'train/good').glob('*.png'))
    bad = sorted((data / category / 'train/bad').glob('*.png'))
    test = sorted((data / category / 'test').glob('*.png'))
    if (len(good), len(bad)) != (200, 50) or not test:
        raise ValueError(f'Unexpected dataset layout for {category}')
    good = [good[i] for i in rng.permutation(len(good))]
    bad = [bad[i] for i in rng.permutation(len(bad))]
    return good[:100], good[100:160] + bad[:40], good[160:], bad[40:], test


def train_and_score(data: Path, category: str) -> tuple[dict, list[Path], dict[str, np.ndarray]]:
    normal_bank, fit, val_good, val_bad, test = split_paths(data, category)
    val = val_good + val_bad
    query = fit + val + test
    paths = normal_bank + query
    features = [describe(path, category) for path in paths]
    reference_count = len(normal_bank)
    reference, query_features = features[:reference_count], features[reference_count:]
    bank_global = np.stack([item.global_vector for item in reference])
    global_query = np.stack([item.global_vector for item in query_features])
    center, spread = normalization(bank_global)
    global_knn = nearest_mean((global_query - center) / spread, (bank_global - center) / spread, 5)
    local = local_features(reference, query_features, category)
    # Average top-tail scores across the two scales, standardized on fit normals.
    fit_labels = np.array([int(path.parent.name == 'bad') for path in fit])
    tail = local[:, [3, 8]]
    tail_fit = tail[:len(fit)]
    tail_center, tail_spread = normalization(tail_fit[fit_labels == 0])
    local_knn = ((tail - tail_center) / tail_spread).mean(axis=1)
    hybrid = np.column_stack([global_query, global_knn, local])

    scores = {
        'global_knn': global_knn,
        'local_knn': local_knn,
        'global_logistic': logistic_scores(global_query[:len(fit)], fit_labels, global_query),
        'hybrid_logistic': logistic_scores(hybrid[:len(fit)], fit_labels, hybrid),
    }
    val_y = np.array([0] * len(val_good) + [1] * len(val_bad))
    experiments = {}
    for method, values in scores.items():
        val_scores = values[len(fit):len(fit) + len(val)]
        threshold = validation_threshold(val_y, val_scores)
        ranking, _, _ = ranking_metrics(val_y, val_scores)
        experiments[method] = {
            'threshold': threshold, 'validation': ranking | detection_metrics(val_y, val_scores, threshold),
        }
    selected = max(METHODS, key=lambda name: (
        experiments[name]['validation']['average_precision'], experiments[name]['validation']['f1'],
    ))
    return {
        'normal_reference': [path.relative_to(data).as_posix() for path in normal_bank],
        'fit': [path.relative_to(data).as_posix() for path in fit],
        'validation': [path.relative_to(data).as_posix() for path in val],
        'selected_method': selected,
        'experiments': experiments,
    }, test, {method: values[-len(test):] for method, values in scores.items()}


def font(size: int) -> ImageFont.ImageFont:
    for name in ('Arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def save_roc_figure(curves: dict, output: Path) -> None:
    canvas = Image.new('RGB', (1220, 575), 'white')
    draw = ImageDraw.Draw(canvas)
    colors = ('#64748B', '#2470A0', '#9A4E14', '#12775E')
    legend_names = ('Global kNN', 'Local kNN', 'Global logistic', 'Hybrid logistic')
    draw.text((37, 23), 'Image anomaly detection on the test set', font=font(24), fill='#17243A')
    for index, (category, methods) in enumerate(curves.items()):
        x0, y0 = 73 + index * 604, 405
        width, height = 500, 306
        draw.text((x0, 64), category.capitalize(), font=font(19), fill='#17243A')
        for tick in range(6):
            x_tick, y_tick = x0 + width * tick / 5, y0 - height * tick / 5
            draw.line((x_tick, y0 - height, x_tick, y0), fill='#E4E9EF')
            draw.line((x0, y_tick, x0 + width, y_tick), fill='#E4E9EF')
            draw.text((x_tick, y0 + 7), f'{tick / 5:.1f}', font=font(13), fill='#45546A', anchor='mt')
            draw.text((x0 - 8, y_tick), f'{tick / 5:.1f}', font=font(13), fill='#45546A', anchor='rm')
        draw.line((x0, y0, x0 + width, y0 - height), fill='#BBC3CE')
        draw.text((x0 + width / 2, y0 + 30), 'False positive rate', font=font(15), fill='#24344A', anchor='mt')
        draw.text((x0 + 6, y0 - height + 4), 'True positive rate', font=font(13), fill='#24344A')
        for i, (method, (fpr, tpr, auc)) in enumerate(methods.items()):
            points = list(zip(x0 + width * fpr, y0 - height * tpr))
            draw.line(points, fill=colors[i], width=3)
            legend_x, legend_y = x0 + (i % 2) * 252, y0 + 60 + (i // 2) * 30
            draw.line((legend_x, legend_y + 9, legend_x + 23, legend_y + 9), fill=colors[i], width=3)
            draw.text((legend_x + 32, legend_y), f'{legend_names[i]}  {auc:.3f}', font=font(16), fill='#24344A')
    canvas.save(output)


def save_examples(data: Path, records: list[dict], output: Path) -> None:
    canvas = Image.new('RGB', (950, 510), '#F3F6F9')
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 15), 'Normal and anomalous test images', font=font(23), fill='#17243A')
    for row, category in enumerate(CATEGORIES):
        pool = [item for item in records if item['category'] == category]
        examples = []
        for label in (0, 1):
            group = [item for item in pool if item['label'] == label]
            group.sort(key=lambda item: (item['prediction'] == label, -abs(item['score'] - item['threshold'])))
            examples.extend(group[:2])
        y = 56 + row * 218
        for col, item in enumerate(examples):
            x = 24 + col * 231
            draw.rounded_rectangle((x, y, x + 208, y + 204), radius=7, fill='white')
            with Image.open(data / item['image']) as source:
                sample = source.convert('RGB').resize((146, 146), Image.Resampling.LANCZOS)
            canvas.paste(sample, (x + 31, y + 8))
            category_label = 'bad' if item['label'] else 'good'
            prediction = 'bad' if item['prediction'] else 'good'
            draw.text((x + 8, y + 159), f'{category} / {Path(item["image"]).name}', font=font(14), fill='#17243A')
            color = '#A22D28' if item['prediction'] != item['label'] else '#32605A'
            draw.text((x + 8, y + 179), f'True {category_label} / predicted {prediction}', font=font(13), fill=color)
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output-dir', type=Path, default=PROJECT)
    args = parser.parse_args()
    data = args.data_dir.resolve()
    results, figures = args.output_dir / 'results', args.output_dir / 'figures'
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    runs = {category: train_and_score(data, category) for category in CATEGORIES}
    # The test labels are loaded only after scoring, model selection and threshold selection.
    test_labels = json.loads((data / 'image_anomaly_labels.json').read_text(encoding='utf-8'))
    paths = {path.relative_to(data).as_posix() for _, test, _ in runs.values() for path in test}
    if paths != set(test_labels):
        raise ValueError('Test files and label keys differ')
    summary, splits, curves, records = {}, {}, {}, []
    for category, (details, test, test_scores) in runs.items():
        images = [path.relative_to(data).as_posix() for path in test]
        labels = [test_labels[image] for image in images]
        if any(item['original_category'] != category or item['label'] not in ('good', 'bad') for item in labels):
            raise ValueError(f'Unexpected test label for {category}')
        truth = np.array([int(item['label'] == 'bad') for item in labels])
        splits[category] = {split: details.pop(split) for split in ('normal_reference', 'fit', 'validation')}
        curves[category] = {}
        for method, scores in test_scores.items():
            entry = details['experiments'][method]
            ranking, fpr, tpr = ranking_metrics(truth, scores)
            entry['test'] = ranking | detection_metrics(truth, scores, entry['threshold'])
            curves[category][method] = (fpr, tpr, ranking['auroc'])
        selected = details['selected_method']
        threshold = details['experiments'][selected]['threshold']
        for image, label, score in zip(images, truth, test_scores[selected]):
            records.append({
                'image': image, 'category': category, 'label': int(label), 'method': selected,
                'score': float(score), 'threshold': threshold, 'prediction': int(score >= threshold),
            })
        details['test_counts'] = {'good': int((truth == 0).sum()), 'bad': int(truth.sum())}
        summary[category] = details
    with (results / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (results / 'split_manifest.json').write_text(json.dumps(splits, indent=2) + '\n', encoding='utf-8')
    metrics = {'seed': SEED, 'categories': summary}
    (results / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    save_roc_figure(curves, figures / 'test_roc.png')
    save_examples(data, records, figures / 'test_examples.png')
    for category, entry in summary.items():
        method = entry['selected_method']
        print(category, method, json.dumps(entry['experiments'][method]['test']), flush=True)


if __name__ == '__main__':
    main()
