"""Paths and label checks shared by the local validation tools."""

import csv
import importlib.util
import math
from pathlib import Path
import unicodedata


VALIDATION = Path(__file__).resolve().parent
ROOT = VALIDATION.parent
TEMPLATE = ROOT / "template-aidl-final-exam-main"
DATASET_NAME = "아날로그계기"
DATASET = next(
    (p for p in ROOT.iterdir() if unicodedata.normalize("NFC", p.name) == DATASET_NAME),
    ROOT / DATASET_NAME,
)
IMAGES = DATASET / "사진"
LABELS = DATASET / "라벨링.csv"
SCORE_SCRIPT = TEMPLATE / "scripts" / "score.py"
SPLITS = ("train", "dev", "holdout")
MANIFEST = VALIDATION / "split_v1.csv"

spec = importlib.util.spec_from_file_location("course_score", SCORE_SCRIPT)
official_score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official_score)


def read_labels(path):
    labels = official_score.read_labels(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if sum(1 for _ in csv.DictReader(stream)) != len(labels):
            raise ValueError(f"Repeated filenames in {path}")
    if not labels:
        raise ValueError(f"Empty label file: {path}")
    for name, (low, high, value) in labels.items():
        if not name or Path(name).name != name:
            raise ValueError(f"Expected an image basename in labels: {name!r}")
        if high <= low or not all(map(math.isfinite, (low, high, value, high - low))):
            raise ValueError(f"Invalid labels or full-scale span for {name}")
    return labels


def image_paths(directory, labels):
    files = {p.name: p for p in directory.iterdir() if p.is_file()}
    if files.keys() != labels.keys():
        missing = sorted(labels.keys() - files.keys())
        extra = sorted(files.keys() - labels.keys())
        raise ValueError(f"Image/label mismatch. Missing: {missing[:8]}. Extra: {extra[:8]}.")
    return files


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
