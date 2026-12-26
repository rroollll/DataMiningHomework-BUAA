#!/usr/bin/env python3
"""Reproducible, label-independent clustering for the course Cluster images.

Only NumPy and Pillow are required. Labels are used only for evaluation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR.parent / "DM_2026_Dataset" / "Cluster"
RANDOM_SEED = 2026
NUM_CLUSTERS = 6


def unit_norm(values: np.ndarray) -> np.ndarray:
    return values / max(float(np.linalg.norm(values)), 1e-12)


def color_histogram(rgb: np.ndarray) -> np.ndarray:
    height, width, _ = rgb.shape
    parts = []
    for row in range(2):
        for column in range(2):
            y0, y1 = row * height // 2, (row + 1) * height // 2
            x0, x1 = column * width // 2, (column + 1) * width // 2
            region = rgb[y0:y1, x0:x1]
            bins = []
            for channel in range(3):
                hist = np.histogram(region[:, :, channel], bins=8, range=(0, 256))[0]
                bins.extend(np.sqrt(hist / max(hist.sum(), 1)))
            parts.append(unit_norm(np.asarray(bins, dtype=np.float64)))
    return np.concatenate(parts)


def hog_descriptor(gray: np.ndarray, cell_size: int = 16, bins: int = 9) -> np.ndarray:
    gray = np.sqrt(gray.astype(np.float64) / 255.0)
    gradient_y, gradient_x = np.gradient(gray)
    magnitude = np.hypot(gradient_x, gradient_y)
    angle = np.mod(np.degrees(np.arctan2(gradient_y, gradient_x)), 180.0)
    bin_position = angle * bins / 180.0
    lower_bin = np.floor(bin_position).astype(np.int32) % bins
    upper_bin = (lower_bin + 1) % bins
    fraction = bin_position - np.floor(bin_position)

    cells_y = gray.shape[0] // cell_size
    cells_x = gray.shape[1] // cell_size
    cell_histograms = np.zeros((cells_y, cells_x, bins), dtype=np.float64)
    for cell_y in range(cells_y):
        for cell_x in range(cells_x):
            y0, y1 = cell_y * cell_size, (cell_y + 1) * cell_size
            x0, x1 = cell_x * cell_size, (cell_x + 1) * cell_size
            local_mag = magnitude[y0:y1, x0:x1].ravel()
            local_low = lower_bin[y0:y1, x0:x1].ravel()
            local_high = upper_bin[y0:y1, x0:x1].ravel()
            local_fraction = fraction[y0:y1, x0:x1].ravel()
            cell_histograms[cell_y, cell_x] = np.bincount(
                local_low, weights=local_mag * (1.0 - local_fraction), minlength=bins
            ) + np.bincount(
                local_high, weights=local_mag * local_fraction, minlength=bins
            )

    descriptors = []
    epsilon = 1e-8
    for cell_y in range(cells_y - 1):
        for cell_x in range(cells_x - 1):
            block = cell_histograms[cell_y : cell_y + 2, cell_x : cell_x + 2].ravel()
            block /= math.sqrt(float(np.dot(block, block)) + epsilon * epsilon)
            block = np.minimum(block, 0.2)
            block /= math.sqrt(float(np.dot(block, block)) + epsilon * epsilon)
            descriptors.extend(block)
    return np.asarray(descriptors, dtype=np.float64)


def lbp_descriptor(gray: np.ndarray, grid: int = 4) -> np.ndarray:
    center = gray[1:-1, 1:-1]
    code = np.zeros(center.shape, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx]
        code |= ((neighbor >= center).astype(np.uint8) << bit)

    shifted = ((code << 1) & 255) | (code >> 7)
    transitions = np.unpackbits(np.bitwise_xor(code, shifted)[:, :, None], axis=2).sum(axis=2)
    ones = np.unpackbits(code[:, :, None], axis=2).sum(axis=2)
    pattern_bin = np.where(transitions <= 2, ones, 9)

    height, width = pattern_bin.shape
    features = []
    for row in range(grid):
        for column in range(grid):
            y0, y1 = row * height // grid, (row + 1) * height // grid
            x0, x1 = column * width // grid, (column + 1) * width // grid
            hist = np.bincount(pattern_bin[y0:y1, x0:x1].ravel(), minlength=10).astype(np.float64)
            hist = unit_norm(np.sqrt(hist / max(hist.sum(), 1)))
            features.extend(hist)
    return np.asarray(features, dtype=np.float64)


def extract_image_features(path: Path, size: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with Image.open(path) as source:
        image = source.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    rgb = np.asarray(image, dtype=np.uint8)
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return hog_descriptor(gray), color_histogram(rgb), lbp_descriptor(gray)


def pca_scores(features: np.ndarray, dimensions: int) -> tuple[np.ndarray, float]:
    centered = features - features.mean(axis=0, keepdims=True)
    gram = centered @ centered.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    keep = min(dimensions, int(np.count_nonzero(eigenvalues > 1e-10)))
    scores = eigenvectors[:, :keep] * np.sqrt(eigenvalues[:keep])[None, :]
    explained = float(eigenvalues[:keep].sum() / max(eigenvalues.sum(), 1e-12))
    return scores, explained


def kmeans(features: np.ndarray, clusters: int, seed: int, restarts: int = 12, max_iter: int = 150) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_labels, best_centers, best_inertia = None, None, float("inf")
    sample_count = features.shape[0]
    for _ in range(restarts):
        centers = [features[rng.integers(sample_count)]]
        closest_sq = np.sum((features - centers[0]) ** 2, axis=1)
        for _ in range(1, clusters):
            total = closest_sq.sum()
            candidate = rng.integers(sample_count) if total <= 0 else rng.choice(sample_count, p=closest_sq / total)
            centers.append(features[candidate])
            closest_sq = np.minimum(closest_sq, np.sum((features - centers[-1]) ** 2, axis=1))
        centers_array = np.asarray(centers).copy()
        previous_labels = None
        for _ in range(max_iter):
            distances = np.sum(features * features, axis=1)[:, None] + np.sum(centers_array * centers_array, axis=1)[None, :] - 2.0 * features @ centers_array.T
            labels = np.argmin(distances, axis=1)
            if previous_labels is not None and np.array_equal(labels, previous_labels):
                break
            previous_labels = labels.copy()
            for cluster in range(clusters):
                members = features[labels == cluster]
                if len(members):
                    centers_array[cluster] = members.mean(axis=0)
                else:
                    centers_array[cluster] = features[int(np.argmax(np.min(distances, axis=1)))]
        inertia = float(np.sum((features - centers_array[labels]) ** 2))
        if inertia < best_inertia:
            best_labels, best_centers, best_inertia = labels.copy(), centers_array.copy(), inertia
    assert best_labels is not None and best_centers is not None
    return best_labels, best_centers, best_inertia


def gaussian_log_probabilities(
    features: np.ndarray, centers: np.ndarray, variances: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    log_probability = np.empty((len(features), len(centers)), dtype=np.float64)
    log_weights = np.log(np.maximum(weights, 1e-12))
    for cluster, (center, variance) in enumerate(zip(centers, variances)):
        difference = features - center
        log_probability[:, cluster] = log_weights[cluster] - 0.5 * (
            np.log(2.0 * np.pi * variance).sum() + (difference * difference / variance).sum(axis=1)
        )
    return log_probability


def gaussian_mixture_diagonal(features: np.ndarray, clusters: int, seed: int) -> np.ndarray:
    labels, centers, _ = kmeans(features, clusters, seed, restarts=4, max_iter=100)
    global_variance = np.maximum(features.var(axis=0), 1e-5)
    variances = np.empty_like(centers)
    weights = np.empty(clusters, dtype=np.float64)
    for cluster in range(clusters):
        members = features[labels == cluster]
        variances[cluster] = np.maximum(members.var(axis=0), global_variance * 0.05) if len(members) else global_variance
        weights[cluster] = max(len(members), 1) / len(features)
    for _ in range(120):
        log_probability = gaussian_log_probabilities(features, centers, variances, weights)
        row_max = log_probability.max(axis=1, keepdims=True)
        probability = np.exp(log_probability - row_max)
        responsibilities = probability / np.maximum(probability.sum(axis=1, keepdims=True), 1e-300)
        effective = responsibilities.sum(axis=0)
        new_centers = (responsibilities.T @ features) / np.maximum(effective[:, None], 1e-12)
        new_variances = np.empty_like(variances)
        for cluster in range(clusters):
            difference = features - new_centers[cluster]
            new_variances[cluster] = np.maximum(
                (responsibilities[:, cluster, None] * difference * difference).sum(axis=0) / max(effective[cluster], 1e-12),
                global_variance * 0.02,
            )
        new_weights = effective / len(features)
        converged = np.max(np.abs(new_centers - centers)) < 1e-5
        centers, variances, weights = new_centers, new_variances, new_weights
        if converged:
            break
    return np.argmax(gaussian_log_probabilities(features, centers, variances, weights), axis=1)


def pairwise_distances(features: np.ndarray) -> np.ndarray:
    norms = np.sum(features * features, axis=1)
    squared = np.maximum(norms[:, None] + norms[None, :] - 2.0 * features @ features.T, 0.0)
    np.fill_diagonal(squared, 0.0)
    return np.sqrt(squared)


def silhouette_score(features: np.ndarray, labels: np.ndarray) -> float:
    distances = pairwise_distances(features)
    unique = np.unique(labels)
    if not 2 <= len(unique) < len(labels):
        raise ValueError("Silhouette requires between 2 and n-1 nonempty clusters")
    means = np.empty((len(features), len(unique)), dtype=np.float64)
    cluster_sizes = []
    for index, cluster in enumerate(unique):
        members = labels == cluster
        means[:, index] = distances[:, members].mean(axis=1)
        cluster_sizes.append(int(members.sum()))
    own_indices = np.searchsorted(unique, labels)
    own_sizes = np.asarray(cluster_sizes)[own_indices]
    own = means[np.arange(len(labels)), own_indices]
    own *= own_sizes / np.maximum(own_sizes - 1, 1)
    means[np.arange(len(labels)), own_indices] = np.inf
    other = means.min(axis=1)
    denominator = np.maximum(own, other)
    scores = np.divide(other - own, denominator, out=np.zeros_like(own), where=denominator > 0)
    scores[own_sizes == 1] = 0.0
    return float(scores.mean())


def adjusted_rand_index(truth: np.ndarray, predicted: np.ndarray) -> float:
    true_values, true_codes = np.unique(truth, return_inverse=True)
    pred_values, pred_codes = np.unique(predicted, return_inverse=True)
    table = np.zeros((len(true_values), len(pred_values)), dtype=np.int64)
    np.add.at(table, (true_codes, pred_codes), 1)
    choose_two = lambda values: values * (values - 1) / 2.0
    index = choose_two(table).sum()
    row_sum = choose_two(table.sum(axis=1)).sum()
    column_sum = choose_two(table.sum(axis=0)).sum()
    total = choose_two(np.asarray([len(truth)])).sum()
    expected = row_sum * column_sum / max(total, 1.0)
    maximum = 0.5 * (row_sum + column_sum)
    return float((index - expected) / (maximum - expected)) if maximum != expected else 1.0


def normalized_mutual_information(truth: np.ndarray, predicted: np.ndarray) -> float:
    _, true_codes = np.unique(truth, return_inverse=True)
    _, pred_codes = np.unique(predicted, return_inverse=True)
    table = np.zeros((true_codes.max() + 1, pred_codes.max() + 1), dtype=np.float64)
    np.add.at(table, (true_codes, pred_codes), 1.0)
    probabilities = table / len(truth)
    true_marginal, pred_marginal = probabilities.sum(axis=1), probabilities.sum(axis=0)
    expected = true_marginal[:, None] * pred_marginal[None, :]
    nonzero = probabilities > 0
    mutual_information = float(np.sum(probabilities[nonzero] * np.log(probabilities[nonzero] / expected[nonzero])))
    true_entropy = -float(np.sum(true_marginal[true_marginal > 0] * np.log(true_marginal[true_marginal > 0])))
    pred_entropy = -float(np.sum(pred_marginal[pred_marginal > 0] * np.log(pred_marginal[pred_marginal > 0])))
    return mutual_information / max(math.sqrt(true_entropy * pred_entropy), 1e-12)


def matched_accuracy(truth: np.ndarray, predicted: np.ndarray) -> tuple[float, list[list[int]], dict[str, str]]:
    names, true_codes = np.unique(truth, return_inverse=True)
    clusters, pred_codes = np.unique(predicted, return_inverse=True)
    table = np.zeros((len(names), len(clusters)), dtype=np.int64)
    np.add.at(table, (true_codes, pred_codes), 1)
    if len(names) != len(clusters):
        raise ValueError("Exhaustive matching expects the same number of classes and clusters")
    best_columns = max(itertools.permutations(range(len(clusters))), key=lambda columns: sum(table[row, columns[row]] for row in range(len(names))))
    correct = sum(table[row, best_columns[row]] for row in range(len(names)))
    mapping = {f"cluster_{clusters[column]}": str(names[row]) for row, column in enumerate(best_columns)}
    return float(correct / len(truth)), table.tolist(), mapping


def make_svg(points: np.ndarray, labels: np.ndarray, output_path: Path) -> None:
    palette = ["#3B82F6", "#F97316", "#10B981", "#A855F7", "#EF4444", "#EAB308", "#06B6D4", "#EC4899"]
    x, y = points[:, 0], points[:, 1]
    x_min, x_max, y_min, y_max = float(x.min()), float(x.max()), float(y.min()), float(y.max())
    width, height, margin = 900, 650, 55
    x_span, y_span = max(x_max - x_min, 1e-12), max(y_max - y_min, 1e-12)
    circles = []
    for point_x, point_y, cluster in zip(x, y, labels):
        screen_x = margin + (point_x - x_min) / x_span * (width - 2 * margin)
        screen_y = height - margin - (point_y - y_min) / y_span * (height - 2 * margin)
        circles.append(f'<circle cx="{screen_x:.2f}" cy="{screen_y:.2f}" r="4.2" fill="{palette[int(cluster) % len(palette)]}" fill-opacity="0.78"/>')
    legend = []
    for cluster in sorted(np.unique(labels)):
        legend.append(f'<circle cx="{width - 140}" cy="{75 + int(cluster) * 24}" r="5" fill="{palette[int(cluster) % len(palette)]}"/>')
        legend.append(f'<text x="{width - 126}" y="{79 + int(cluster) * 24}" font-size="13" fill="#1f2937">cluster {int(cluster)}</text>')
    body = "\n".join(circles + legend)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width/2}" y="28" text-anchor="middle" font-size="18" font-family="sans-serif" fill="#111827">PCA 2D projection of 6-cluster solution</text>
<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#6b7280"/>
<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#6b7280"/>
{body}
<text x="{width/2}" y="{height-12}" text-anchor="middle" font-size="13" font-family="sans-serif" fill="#4b5563">principal component 1</text>
<text x="18" y="{height/2}" text-anchor="middle" font-size="13" font-family="sans-serif" fill="#4b5563" transform="rotate(-90 18 {height/2})">principal component 2</text>
</svg>'''
    output_path.write_text(svg, encoding="utf-8")


def write_contact_sheet(image_paths: list[Path], labels: np.ndarray, output_path: Path) -> None:
    columns, tile_width, tile_height = 3, 240, 220
    rows = math.ceil(len(image_paths) / columns)
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("Arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for index, path in enumerate(image_paths):
        with Image.open(path) as image:
            image.thumbnail((tile_width - 20, tile_height - 50), Image.Resampling.LANCZOS)
            x = (index % columns) * tile_width + (tile_width - image.width) // 2
            y = (index // columns) * tile_height + 8
            sheet.paste(image.convert("RGB"), (x, y))
        label_y = (index // columns) * tile_height + tile_height - 32
        draw.text(((index % columns) * tile_width + 12, label_y), f"cluster {int(labels[index])}: {path.name}", fill="#111827", font=font)
    sheet.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    dataset_dir = args.data_dir.resolve()
    image_dir = dataset_dir / "dataset"
    results_dir, figures_dir = PROJECT_DIR / "results", PROJECT_DIR / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(image_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {image_dir}")

    started = time.perf_counter()
    descriptors = [extract_image_features(path) for path in image_paths]
    hog, color, lbp = (np.stack(group) for group in zip(*descriptors))
    feature_sets = {
        "hog": hog,
        "hog_color": np.concatenate([hog, 0.8 * color], axis=1),
        "hog_color_lbp": np.concatenate([hog, 0.8 * color, 0.8 * lbp], axis=1),
    }
    experiments, stored = [], {}
    for name, raw_features in feature_sets.items():
        reduced, pca_ratio = pca_scores(raw_features, 64)
        km_labels, centers, inertia = kmeans(reduced, NUM_CLUSTERS, RANDOM_SEED, restarts=12)
        result = {
            "feature_set": name,
            "algorithm": "kmeans",
            "dimensions_before_pca": int(raw_features.shape[1]),
            "dimensions_after_pca": int(reduced.shape[1]),
            "pca_variance_ratio": pca_ratio,
            "silhouette": silhouette_score(reduced, km_labels),
            "inertia": inertia,
        }
        experiments.append(result)
        stored[name] = (reduced, km_labels, centers)

    selected_feature = max(experiments, key=lambda item: item["silhouette"])["feature_set"]
    selected_reduced = stored[selected_feature][0]
    gmm_labels = gaussian_mixture_diagonal(selected_reduced, NUM_CLUSTERS, RANDOM_SEED + 1)
    gmm_result = {
        "feature_set": selected_feature,
        "algorithm": "diagonal_gaussian_mixture",
        "dimensions_after_pca": int(selected_reduced.shape[1]),
        "silhouette": silhouette_score(selected_reduced, gmm_labels),
    }
    experiments.append(gmm_result)

    reduced, final_labels, centers = stored[selected_feature]
    stability = []
    for seed in (7, 42, 2027):
        labels, _, _ = kmeans(reduced, NUM_CLUSTERS, seed)
        stability.append({"seed": seed, "ari_against_main_partition": adjusted_rand_index(final_labels, labels)})

    # Load the reference labels only after every unsupervised model has been fit.
    label_map = json.loads((dataset_dir / "cluster_labels.json").read_text(encoding="utf-8"))
    if set(label_map) != {path.name for path in image_paths}:
        raise ValueError("The label file and image filenames do not agree")
    truth = np.asarray([label_map[path.name] for path in image_paths])
    for result in experiments:
        predicted = gmm_labels if result["algorithm"] == "diagonal_gaussian_mixture" else stored[result["feature_set"]][1]
        accuracy, confusion, mapping = matched_accuracy(truth, predicted)
        result.update({
            "matrix_row_classes": np.unique(truth).tolist(),
            "matrix_column_cluster_ids": np.unique(predicted).tolist(),
            "ari": adjusted_rand_index(truth, predicted),
            "nmi": normalized_mutual_information(truth, predicted),
            "matched_accuracy": accuracy,
            "confusion_matrix_rows_true_columns_cluster": confusion,
            "cluster_to_class_for_evaluation_only": mapping,
        })

    final_result = next(item for item in experiments if item["feature_set"] == selected_feature and item["algorithm"] == "kmeans")
    squared = np.sum(reduced * reduced, axis=1)[:, None] + np.sum(centers * centers, axis=1)[None, :] - 2.0 * reduced @ centers.T
    distances = np.sqrt(np.maximum(squared, 0.0))
    margins = np.partition(distances, 1, axis=1)[:, 1] - distances.min(axis=1)

    with (results_dir / "cluster_assignments.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "cluster_id", "nearest_center_distance", "distance_margin", "ground_truth_for_evaluation_only"])
        for path, cluster, nearest, margin, class_name in zip(image_paths, final_labels, distances.min(axis=1), margins, truth):
            writer.writerow([path.name, int(cluster), f"{nearest:.8f}", f"{margin:.8f}", class_name])

    cluster_summary, exemplars = [], []
    for cluster in sorted(np.unique(final_labels)):
        members = np.flatnonzero(final_labels == cluster)
        counts = Counter(truth[members].tolist())
        exemplar_index = int(members[np.argmin(distances[members, cluster])])
        exemplar = image_paths[exemplar_index]
        exemplars.append((exemplar, int(cluster)))
        cluster_summary.append({
            "cluster_id": int(cluster),
            "size": int(len(members)),
            "ground_truth_counts_for_evaluation_only": dict(sorted(counts.items())),
            "nearest_exemplar": exemplar.name,
        })

    report = {
        "dataset": dataset_dir.name,
        "sample_count": len(image_paths),
        "class_count_used_as_k": NUM_CLUSTERS,
        "class_distribution_for_evaluation_only": dict(sorted(Counter(truth.tolist()).items())),
        "random_seed": RANDOM_SEED,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "experiments": experiments,
        "selected_feature_by_silhouette": selected_feature,
        "selected_kmeans_result": final_result,
        "kmeans_seed_stability": stability,
        "cluster_summary": cluster_summary,
        "runtime_seconds_including_feature_extraction": time.perf_counter() - started,
    }
    (results_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(results_dir / "pca_projection.npz", coordinates=reduced[:, :2], cluster_ids=final_labels, filenames=np.asarray([path.name for path in image_paths]))
    make_svg(reduced[:, :2], final_labels, figures_dir / "pca_clusters.svg")
    write_contact_sheet([item[0] for item in exemplars], np.asarray([item[1] for item in exemplars]), figures_dir / "cluster_exemplars.png")
    print(json.dumps({"selected_feature": selected_feature, "experiments": experiments, "cluster_summary": cluster_summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
