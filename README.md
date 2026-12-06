# Analog pressure gauge recognition

Final project for 인공지능융합설계및실험. The program reads an analog gauge JPEG and returns the scale minimum, scale maximum, and needle reading in Pascals. Phase 0 establishes the unchanged course template baseline, a dataset audit, and a grouped evaluation workflow. The current predictor emits the template constant `(0, 1_000_000, 0)` Pa.

## Working directories

| Location | Contents |
|---|---|
| `final_project_instructions.pdf` | Professor's 44-page brief |
| `template-aidl-final-exam-main/` | Course template and eventual Docker build and submission root |
| `아날로그계기/사진/` and `아날로그계기/라벨링.csv` | Local public JPEGs and UTF-8 BOM labels in Pa |
| `validation/` | Audit, frozen split, scoring and timing wrapper, optional ONNX probe |
| `artifacts/` | Generated local evidence, excluded by Git and outside the build context |

## Reproduce the public baseline and split

Run these commands from the project root. The evaluator uses the Python standard library. Python 3.12 is the development and Docker reference version.

```sh
python3 validation/evaluate.py --baseline --split all --repeat 5 --out-dir artifacts/baseline-local
```

The wrapper runs the original predictor in fresh processes, sets the official environment variables, checks CSV coverage, and invokes the original `scripts/score.py`. Expect 23/506 (4.55%) with 506 valid, unique rows. Wall time includes process startup and excludes staging and scoring. The metrics JSON includes the raw duration for each run.

The image audit requires Pillow and NumPy. This Mac has an ignored `.venv-validation` with the pinned dependencies. Use the first two commands to recreate that environment elsewhere, then regenerate the split and compare it to the frozen manifest.

```sh
uv venv --python 3.12 .venv-validation
uv pip install --python .venv-validation/bin/python -r validation/requirements.txt
.venv-validation/bin/python validation/audit_dataset.py --out-dir artifacts/dataset-recheck
cmp validation/split_v1.csv artifacts/dataset-recheck/split.csv
```

Pass `--images` and `--labels` when the dataset lives elsewhere. The audit records JPEG dimensions, EXIF orientation, duplicate content, similar-photo candidates, and split distributions. Thumbnails and matching are used for grouping only. The frozen split contains 304 train, 105 dev, and 97 holdout images. Compare and tune on dev, and reserve holdout for a frozen model. All-public scoring above is for the original constant reference.

## Score an inference change

Use an empty output directory for each experiment. Place all evaluator flags before `--run`. The predictor sees only the selected split's images in its input directory.

```sh
python3 validation/evaluate.py --split dev --out-dir artifacts/dev-run-01 \
  --run python3 template-aidl-final-exam-main/predict.py
python3 validation/evaluate.py --split dev --out-dir artifacts/dev-score-01 \
  --predictions /path/to/dev-predictions.csv --seconds 12.34
```

An optional `--trace` file accepts JSON Lines with one record per observed image. `stages_ms` contains nonnegative milliseconds per stage and `error_category` can be `decode`, `detection`, `needle`, `ocr`, `unit`, `range`, `perspective`, or `other`. A record can omit either field. Use dev for per-image diagnoses. An incorrect row without a trace category is counted as `unattributed`.

```json
{"filename":"gauge.jpg","stages_ms":{"decode":3.4,"detection":81.2,"ocr":32.1},"error_category":"unit"}
```

## Run offline on Linux ARM64

The official build and runtime contract is documented in the course template. The following builds from the template directory and passes the grader's container flags. Choose an empty output directory and use paths accessible to the Docker engine.

```sh
gauge_project_root="$PWD"
mkdir -p "$gauge_project_root/artifacts/docker-local"
docker build --platform linux/arm64 --progress=plain -t aidl-gauge-local "$gauge_project_root/template-aidl-final-exam-main"
docker run --rm --platform linux/arm64 --network none --cpus 4 --memory 8g --memory-swap 8g \
  --pids-limit 4096 --cap-drop ALL --security-opt no-new-privileges --ulimit nofile=8192:8192 \
  -v "$gauge_project_root/아날로그계기/사진:/data/images:ro" \
  -v "$gauge_project_root/artifacts/docker-local:/out" \
  -e INPUT_DIR=/data/images -e OUTPUT_CSV=/out/predictions.csv aidl-gauge-local
python3 template-aidl-final-exam-main/scripts/score.py artifacts/docker-local/predictions.csv \
  --labels '아날로그계기/라벨링.csv'
```

The original `scripts/run_local.sh` also accepts an absolute image directory. It scores against the default `아날로그계기/라벨링.csv` relative to the template directory, so its original all-in-one layout needs the public dataset there or a local link. Its timing is rounded to whole seconds. Use official Docker container timestamps for throughput comparisons. The original `sh scripts/pack.sh` runs from the template root and produces `submission.tar.gz` there. Keep the course dataset, validation artifacts, and local virtual environments outside that root.

## Models and training status

The current Docker image uses Python 3.12 and the standard library. The first recognition candidate is a public gauge pose graph paired with PP-OCRv6 Tiny text detection and recognition. ETH's separately pretrained YOLOv8n detector and needle segmenter are the real-image comparator. The ONNX assets were loaded locally for a CPU probe. `EXPERIMENTS.md` records revisions, graph hashes, benchmarks, and the pose export's embedded AGPL-3.0 notice. Resolve the applicable terms before bundling a gauge checkpoint. The proposed OCR checkpoints carry Apache-2.0 labels from PaddlePaddle. Phase 0 used zero-tensor graph probes and the constant template run. The roadmap covers training if the dev results justify it.

- [ETH code and checkpoint source](https://github.com/ethz-asl/analog_gauge_reader/tree/518cdfaab1e9c7cdabb1ef957e45311fe3f6a47a), [ETH MIT code license](https://github.com/ethz-asl/analog_gauge_reader/blob/main/LICENSE.md)
- [MV2NPP pose model card](https://huggingface.co/uhyon/mv2npp-gauge-pose), [Ultralytics licensing terms](https://www.ultralytics.com/license)
- [PaddleOCR Tiny detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx), [PaddleOCR Tiny recognizer](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx)

See [PLAN.md](PLAN.md) for implementation order, [EXPERIMENTS.md](EXPERIMENTS.md) for measured results and course ambiguities, and [AGENTS.md](AGENTS.md) for the persistent project requirements.
