"""Run the unchanged course scorer and save local validation diagnostics."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from common import (
    IMAGES, LABELS, MANIFEST, SCORE_SCRIPT, SPLITS, TEMPLATE,
    image_paths, official_score, read_labels, write_csv,
)


FIELDS = official_score.FIELDS
TOLERANCE = official_score.TOLERANCE
STAGE_ERRORS = ("decode", "detection", "needle", "ocr", "unit", "range", "perspective", "other")
CSV_SIZE_LIMIT = 4_000_000


def read_manifest(path, labels):
    names = {}
    group_splits = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name, group, split = row["filename"], row["group_id"], row["split"]
            if name in names or not group or split not in SPLITS:
                raise ValueError(f"Invalid manifest row: {row}")
            if group_splits.setdefault(group, split) != split:
                raise ValueError(f"Gauge group {group} crosses a split boundary")
            names[name] = (group, split)
    if names.keys() != labels.keys():
        raise ValueError("The manifest must list every labelled filename exactly once")
    return names


def read_trace(path, selected):
    trace = {}
    if path is None:
        return trace
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            name = record["filename"]
            if name not in selected or name in trace:
                raise ValueError(f"Unexpected or repeated trace filename: {name}")
            category = record.get("error_category")
            if category is not None and category not in STAGE_ERRORS:
                raise ValueError(f"Invalid trace error category for {name}: {category}")
            for stage, ms in record.get("stages_ms", {}).items():
                if not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms < 0:
                    raise ValueError(f"Invalid trace duration for {name}/{stage}: {ms}")
            trace[name] = record
    return trace


def check_predictions(path, labels):
    data = path.read_bytes()
    predictions, rows, invalid, unknown = official_score.parse(data.decode("utf-8"), labels)
    contract = {
        "data_rows": rows,
        "valid_expected_filenames": len(predictions),
        "missing": len(labels) - len(predictions),
        "invalid": invalid,
        "unknown": unknown,
        "duplicate_valid_rows": rows - invalid - unknown - len(predictions),
        "bytes": len(data),
        "within_size_limit": len(data) <= CSV_SIZE_LIMIT,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    contract["valid"] = (
        contract["within_size_limit"]
        and not any(contract[key] for key in ("missing", "invalid", "unknown", "duplicate_valid_rows"))
    )
    return predictions, contract


def stage_summary(trace):
    stages = defaultdict(list)
    for record in trace.values():
        for stage, latency in record.get("stages_ms", {}).items():
            stages[stage].append(latency)
    return {
        stage: {
            "samples": len(times),
            "median_ms": statistics.median(times),
            "p95_ms_nearest_rank": sorted(times)[math.ceil(0.95 * len(times)) - 1],
            "total_ms": sum(times),
        }
        for stage, times in sorted(stages.items())
    }


def diagnostics(labels, predictions, membership, trace):
    rows = []
    errors = [[] for _ in FIELDS]
    group_hits = defaultdict(list)
    patterns = Counter()
    missed_categories = Counter()
    slices = defaultdict(list)
    for name, truth in labels.items():
        span = truth[1] - truth[0]
        values = predictions.get(name)
        each = [abs(a - b) / span for a, b in zip(values, truth)] if values is not None else [math.inf] * 3
        passed = [error <= TOLERANCE for error in each]
        hit = all(passed)
        category = trace.get(name, {}).get("error_category")
        if not hit:
            missed_categories[category or "unattributed"] += 1
        group = membership[name][0]
        group_hits[group].append(hit)
        patterns["+".join(field for field, passes in zip(FIELDS, passed) if not passes) or "pass"] += 1
        key = "negative_minimum" if truth[0] < 0 else "positive_minimum" if truth[0] > 0 else "zero_minimum"
        slices[key].append(hit)
        value_slice = "value_at_minimum" if truth[2] == truth[0] else "value_off_minimum"
        slices[value_slice].append(hit)
        for field_errors, error in zip(errors, each):
            field_errors.append(error)
        error_values = [error if math.isfinite(error) else "" for error in each]
        rows.append((name, group, int(hit), *error_values, category or ""))

    field_stats = {}
    for field, field_errors in zip(FIELDS, errors):
        finite = [error for error in field_errors if math.isfinite(error)]
        within = sum(error <= TOLERANCE for error in field_errors)
        field_stats[field] = {
            "within_5pct": within,
            "pass_rate": within / len(labels),
            "within_2pct": sum(error <= 0.02 for error in field_errors),
            "median_abs_error_full_scale_present_rows": statistics.median(finite) if finite else None,
        }
    return rows, {
        "groups": len(group_hits),
        "mean_per_group_image_pass_rate": statistics.mean(statistics.mean(hits) for hits in group_hits.values()),
        "per_output": field_stats,
        "failed_outputs": dict(patterns),
        "slices": {key: {"images": len(hits), "correct": sum(hits)} for key, hits in sorted(slices.items())},
        "misses_by_trace_category": dict(missed_categories),
        "trace_images": len(trace),
        "stage_latency": stage_summary(trace),
    }


def run_predictor(command, inputs, out_dir, repeat, labels):
    runs = []
    with tempfile.TemporaryDirectory(prefix="gauge-input-") as work:
        for name, path in inputs.items():
            (Path(work) / name).symlink_to(path.resolve())
        for index in range(1, repeat + 1):
            destination = (out_dir / f"predictions-{index}.csv").resolve()
            log = out_dir / f"run-{index}.log"
            env = {**os.environ, "INPUT_DIR": work, "OUTPUT_CSV": str(destination)}
            started = time.perf_counter()
            with log.open("wb") as stream:
                result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            elapsed = time.perf_counter() - started
            if result.returncode or not destination.is_file():
                raise SystemExit(f"Predictor exited with {result.returncode} or failed to write a CSV. See {log}")
            predicted, contract = check_predictions(destination, labels)
            runs.append({"seconds": elapsed, "csv": destination.name, "contract": contract})
    return destination, predicted, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--split", choices=("all", *SPLITS), default="dev")
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=float, help="Wall time of a supplied predictions CSV")
    parser.add_argument("--repeat", type=int, default=1, help="Number of fresh processes for --baseline or --run")
    parser.add_argument("--trace", type=Path, help="Optional stage timing and failure categories in JSONL")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", action="store_true", help="Run the Phase 0 constant reference")
    source.add_argument("--predictions", type=Path)
    source.add_argument("--run", nargs=argparse.REMAINDER, help="Predictor command, after all other options")
    args = parser.parse_args()
    if args.repeat < 1 or (args.predictions is not None and args.repeat != 1) or args.run == []:
        parser.error("Supply a command and a positive repeat count when running a predictor")
    if args.seconds is not None and (not args.predictions or not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds requires --predictions and a finite positive number")

    all_labels = read_labels(args.labels)
    membership = read_manifest(args.manifest, all_labels)
    labels = {
        name: truth for name, truth in all_labels.items()
        if args.split == "all" or membership[name][1] == args.split
    }
    if not labels:
        parser.error(f"No labels for split {args.split}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any(args.out_dir.iterdir()):
        parser.error("Choose an empty output directory")

    command = [sys.executable, str(TEMPLATE / "predict.py"), "--constant"] if args.baseline else args.run
    if args.predictions is None:
        files = image_paths(args.images, all_labels)
        inputs = {name: files[name] for name in labels}
        csv_path, predicted, runs = run_predictor(command, inputs, args.out_dir, args.repeat, labels)
        seconds = statistics.median(run["seconds"] for run in runs)
        contracts = [run["contract"] for run in runs]
    else:
        csv_path = args.predictions
        predicted, contract = check_predictions(csv_path, labels)
        contracts = [contract]
        runs = []
        seconds = args.seconds

    with tempfile.TemporaryDirectory(prefix="gauge-labels-") as work:
        label_slice = Path(work) / "labels.csv"
        write_csv(label_slice, ("filename", *FIELDS), ((name, *values) for name, values in labels.items()))
        score_cmd = [sys.executable, str(SCORE_SCRIPT), str(csv_path), "--labels", str(label_slice)]
        if seconds is not None:
            score_cmd += ["--seconds", str(seconds)]
        official = subprocess.run(score_cmd, check=True, capture_output=True, text=True, encoding="utf-8").stdout

    trace = read_trace(args.trace, labels)
    rows, report = diagnostics(labels, predicted, membership, trace)
    report.update({
        "split": args.split,
        "images": len(labels),
        "official_score": official.splitlines()[0],
        "contract": contracts[-1],
        "median_or_supplied_seconds": seconds,
        "seconds_per_image": None if seconds is None else seconds / len(labels),
        "process_runs": runs,
        "prediction_hashes_agree": len({c["sha256"] for c in contracts}) == 1,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "label_file_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
    })
    (args.out_dir / "official_score.txt").write_text(official, encoding="utf-8")
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.split in {"train", "dev"}:
        write_csv(
            args.out_dir / "errors.csv",
            ("filename", "group_id", "all_within_5pct", *(f"{f}_error_fs" for f in FIELDS), "error_category"),
            rows,
        )
    print(official, end="")
    if not all(contract["valid"] for contract in contracts):
        raise SystemExit(f"CSV contract failed. See {args.out_dir / 'metrics.json'} for counts and hashes.")


if __name__ == "__main__":
    main()
