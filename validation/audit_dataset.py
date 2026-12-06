"""Audit public JPEGs and regenerate the frozen, gauge-grouped split."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

import numpy as np
from PIL import Image, ImageOps

from common import IMAGES, LABELS, ROOT, SPLITS, VALIDATION, image_paths, read_labels, write_csv


THUMB_SIDE = 32
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
SPAN_CUTS = (100_000, 1_000_000, 10_000_000)
SEED = 20261206
REVIEWED = VALIDATION / "related_gauges.csv"


def inspect_images(files):
    byte_groups = defaultdict(list)
    pixel_groups = defaultdict(list)
    sizes = {}
    thumbs = []
    exif = Counter()
    inventory = hashlib.sha256()
    total_bytes = 0
    for name, path in files.items():
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        total_bytes += len(data)
        inventory.update(f"{name}\0{digest}\n".encode())
        byte_groups[digest].append(name)
        with Image.open(path) as image:
            if image.format != "JPEG":
                raise ValueError(f"Expected JPEG data: {path}")
            orientation = image.getexif().get(274)
            exif[str(orientation) if orientation is not None else "absent"] += 1
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            sizes[name] = rgb.size
            pixel_groups[(rgb.size, hashlib.sha256(rgb.tobytes()).hexdigest())].append(name)
            thumb = rgb.resize((THUMB_SIDE, THUMB_SIDE), Image.Resampling.LANCZOS)
            thumbs.append(np.asarray(thumb, dtype=np.int16))
    stats = {
        "total_jpeg_bytes": total_bytes,
        "image_inventory_sha256": inventory.hexdigest(),
        "exif_orientation": dict(exif),
        "short_side_px": summary(min(size) for size in sizes.values()),
        "long_side_px": summary(max(size) for size in sizes.values()),
    }
    duplicate_bytes = sorted(group for group in byte_groups.values() if len(group) > 1)
    duplicate_pixels = sorted(group for group in pixel_groups.values() if len(group) > 1)
    return np.stack(thumbs), sizes, duplicate_bytes, duplicate_pixels, stats


def summary(values):
    values = list(values)
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def visual_candidates(names, thumbs, sizes):
    aspects = np.array([math.log(sizes[name][0] / sizes[name][1]) for name in names])
    for i, thumb in enumerate(thumbs[:-1]):
        diff = np.abs(thumb - thumbs[i + 1 :]).mean(axis=3)
        mae = diff.mean(axis=(1, 2))
        # Trim the quarter of the 4x4 tiles with the largest changes, such as the needle.
        tiles = diff.reshape(-1, 8, 4, 8, 4).mean(axis=(2, 4)).reshape(-1, 64)
        trimmed = np.partition(tiles, 47, axis=1)[:, :48].mean(axis=1)
        aspect_delta = np.abs(aspects[i + 1 :] - aspects[i])
        candidates = (aspect_delta <= 0.1) & ((mae <= 22) | (trimmed <= 12))
        for j in np.flatnonzero(candidates):
            matched = mae[j] <= 12 or trimmed[j] <= 8
            yield names[i], names[i + 1 + j], round(float(mae[j]), 5), round(float(trimmed[j]), 5), matched


def reviewed_links(path, names):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            first, second = row["image_a"], row["image_b"]
            if first == second or first not in names or second not in names or not row["evidence"].strip():
                raise ValueError(f"Invalid reviewed link in {path}: {row}")
            yield first, second


def gauge_groups(names, edges):
    parents = dict(zip(names, names))

    def root(name):
        while parents[name] != name:
            name = parents[name]
        return name

    for first, second in edges:
        left, right = sorted((root(first), root(second)))
        parents[right] = left

    groups = defaultdict(list)
    for name in names:
        groups[root(name)].append(name)
    return [groups[name] for name in sorted(groups)]


def split_features(group, labels):
    # Match broad label distributions using group totals. Exact pressures are absent from the manifest.
    vector = [len(group), 0, 0, 0, 0, 0, 0, 0]
    for name in group:
        low, high, value = labels[name]
        vector[1] += low < 0
        vector[2] += low > 0
        vector[3] += value == low
        vector[4 + bisect_right(SPAN_CUTS, high - low)] += 1
    return vector


def assign_splits(groups, labels, seed):
    n = len(groups)
    if n < len(SPLITS):
        raise ValueError("At least three gauge groups are required for train/dev/holdout")
    held_count = max(1, round(n * SPLIT_FRACTIONS[2]))
    boundaries = (n - 2 * held_count, n - held_count)
    features = np.array([split_features(group, labels) for group in groups])
    targets = np.array(SPLIT_FRACTIONS)[:, None] * features.sum(axis=0)
    weights = np.array([6, 2, 2, 1, 1, 1, 1, 1])
    rng = random.Random(seed)
    order = list(range(n))
    best_cost = math.inf
    for _ in range(4096):
        rng.shuffle(order)
        partitions = np.split(features[order], boundaries)
        counts = np.array([partition.sum(axis=0) for partition in partitions])
        cost = np.sum(weights * ((counts - targets) / np.maximum(targets, 1)) ** 2)
        if cost < best_cost:
            best_cost = cost
            best_order = order.copy()
    return {
        index: split
        for split, indices in zip(SPLITS, np.split(best_order, boundaries))
        for index in indices
    }


def label_stats(names, labels):
    values = [labels[name] for name in names]
    maxima = Counter(high for _, high, _ in values)
    return {
        "images": len(names),
        "minimum_negative": sum(low < 0 for low, _, _ in values),
        "minimum_zero": sum(low == 0 for low, _, _ in values),
        "minimum_positive": sum(low > 0 for low, _, _ in values),
        "maximum_nonpositive": sum(high <= 0 for _, high, _ in values),
        "value_equals_minimum": sum(value == low for low, _, value in values),
        "value_equals_maximum": sum(value == high for _, high, value in values),
        "value_outside_range": sum(not low <= value <= high for low, high, value in values),
        "distinct_ranges": len({(low, high) for low, high, _ in values}),
        "distinct_maxima": len(maxima),
        "top_20_maxima_image_count": sum(count for _, count in maxima.most_common(20)),
        "top_maxima_pa": maxima.most_common(20),
        "max_pa": summary(high for _, high, _ in values),
        "span_pa": summary(high - low for low, high, _ in values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--reviewed-links", type=Path, default=REVIEWED)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "dataset")
    args = parser.parse_args()

    labels = read_labels(args.labels)
    paths = image_paths(args.images, labels)
    files = dict(sorted(paths.items()))
    names = list(files)
    thumbs, sizes, byte_groups, pixel_groups, image_stats = inspect_images(files)
    candidates = list(visual_candidates(names, thumbs, sizes))
    exact_edges = [(group[0], name) for group in byte_groups + pixel_groups for name in group[1:]]
    visual_edges = [(a, b) for a, b, _, _, matched in candidates if matched]
    manual_edges = list(reviewed_links(args.reviewed_links, files))
    groups = gauge_groups(names, exact_edges + visual_edges + manual_edges)
    assignments = assign_splits(groups, labels, args.seed)
    manifest = sorted(
        (name, f"g{i + 1:03d}", assignments[i]) for i, group in enumerate(groups) for name in group
    )
    report = {
        "label_file_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "reviewed_links_sha256": hashlib.sha256(args.reviewed_links.read_bytes()).hexdigest(),
        "labels": label_stats(names, labels),
        "images": image_stats,
        "exact_byte_duplicates": byte_groups,
        "exact_exif_normalized_rgb_duplicates": pixel_groups,
        "duplicate_pixel_groups_with_different_labels": [
            group for group in pixel_groups if len({labels[name] for name in group}) > 1
        ],
        "matched_visual_edges": len(visual_edges),
        "reviewed_edges": len(manual_edges),
        "seed": args.seed,
        "groups": len(groups),
        "group_size_histogram": dict(Counter(map(len, groups))),
        "split": {},
    }
    for split in SPLITS:
        subset = [name for name, _, partition in manifest if partition == split]
        stats = label_stats(subset, labels)
        stats["groups"] = sum(assignment == split for assignment in assignments.values())
        report["split"][split] = stats

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "split.csv", ("filename", "group_id", "split"), manifest)
    write_csv(
        args.out_dir / "visual_candidates.csv",
        ("image_a", "image_b", "mae_rgb", "trimmed_mae_rgb", "matched"),
        candidates,
    )
    (args.out_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(names)} JPEGs, {len(groups)} gauge groups, {len(byte_groups)} exact duplicate sets")
    for split, stats in report["split"].items():
        print(f"{split}: {stats['images']} images across {stats['groups']} groups")
    print(f"Audit and generated split: {args.out_dir}")


if __name__ == "__main__":
    main()
