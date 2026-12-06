"""Provision pinned pretrained weights before running the offline reader."""

import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


POSE = "https://huggingface.co/uhyon/mv2npp-gauge-pose/resolve/f35311d3d839c346ac12fb73aa34048c44df9741"
DET = "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/2ba1506c0380b8f0b03dd142459aac66d4421f6c"
REC = "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/2612ab37152ae0a677521bae4e1e3d4fb4cf7c30"
MODELS = {
    "gauge-pose.onnx": (f"{POSE}/best.onnx", "b4f6583ddf25f5b67fb8e006704ed7a0e5eeeadd8c0430db83f21ceef27c945b"),
    "ocr-det.onnx": (f"{DET}/inference.onnx", "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8"),
    "ocr-rec.onnx": (f"{REC}/inference.onnx", "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6"),
    "ocr-rec.yml": (f"{REC}/inference.yml", "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provision(directory, cache):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in MODELS.items():
        target = directory / name
        if target.is_file() and digest(target) == expected:
            continue
        with NamedTemporaryFile(dir=directory, delete=False) as staged:
            staging_path = Path(staged.name)
        try:
            source = (cache / name).open("rb") if cache else urlopen(url, timeout=60)
            with source, staging_path.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            if digest(staging_path) != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            staging_path.replace(target)
            print(f"Verified {name}", flush=True)
        finally:
            staging_path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, help="Use an existing set of pinned assets")
    args = parser.parse_args()
    provision(args.directory, args.cache)
