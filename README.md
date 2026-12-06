# Analog pressure gauge recognition

Final project for 인공지능융합설계및실험. The Phase 1 reader predicts the printed scale minimum and maximum and the needle reading in Pascals. It combines pretrained gauge pose and OCR with geometric calibration, and writes one CSV row per input image. On the frozen dev split it scored 66/105 (62.86%) with 105 valid rows.

## Working directories

| Location | Contents |
|---|---|
| `final_project_instructions.pdf` | Professor's 44-page brief |
| `template-aidl-final-exam-main/` | Reader, course scripts, and Docker build and submission root |
| `아날로그계기/사진/` and `아날로그계기/라벨링.csv` | Local public JPEGs and UTF-8 BOM labels in Pa |
| `validation/` | Audit, frozen split, scoring and timing wrapper, optional ONNX probe |
| `artifacts/` | Generated local evidence, excluded by Git and outside the build context |

## Reproduce the public baseline and split

Run these commands from the project root. The evaluator uses the Python standard library. Python 3.12 is the development and Docker reference version.

```sh
python3 validation/evaluate.py --baseline --split all --repeat 5 --out-dir artifacts/baseline-local
```

The wrapper runs the Phase 0 constant reference in fresh processes, checks CSV coverage, and invokes the original `scripts/score.py`. Expect 23/506 (4.55%) with 506 valid, unique rows. Wall time includes process startup. The metrics JSON includes the raw duration for each run.

The image audit requires Pillow and NumPy. This Mac has an ignored `.venv-validation` with the pinned dependencies. Use the first two commands to recreate that environment elsewhere, then regenerate the split and compare it to the frozen manifest.

```sh
uv venv --python 3.12 .venv-validation
uv pip install --python .venv-validation/bin/python -r validation/requirements.txt
.venv-validation/bin/python validation/audit_dataset.py --out-dir artifacts/dataset-recheck
cmp validation/split_v1.csv artifacts/dataset-recheck/split.csv
```

Pass `--images` and `--labels` when the dataset lives elsewhere. The audit records JPEG dimensions, EXIF orientation, duplicate content, similar-photo candidates, and split distributions. Thumbnails and matching are used for grouping only. The frozen split contains 304 train, 105 dev, and 97 holdout images. Compare and tune on dev, and reserve holdout for a frozen model. All-public scoring above is for the original constant reference.

## Run and score the pretrained reader locally

From the project root, install the deployment dependencies in a Python 3.12 environment and provision the hash-verified weights. This workspace has a prepared `.venv-phase1` and the weights in `artifacts/phase1-models`.

```sh
uv venv --python 3.12 .venv-phase1
uv pip install --python .venv-phase1/bin/python -r template-aidl-final-exam-main/requirements.txt
.venv-phase1/bin/python template-aidl-final-exam-main/fetch_models.py artifacts/phase1-models
```

Use an empty output directory for each experiment. Place all evaluator flags before `--run`. The predictor sees only the selected split's images in its input directory.

```sh
GAUGE_MODEL_DIR=artifacts/phase1-models GAUGE_TRACE=artifacts/dev-run-01/trace.jsonl \
  .venv-phase1/bin/python validation/evaluate.py --split dev --out-dir artifacts/dev-run-01 \
  --trace artifacts/dev-run-01/trace.jsonl --run \
  .venv-phase1/bin/python template-aidl-final-exam-main/predict.py
```

The reader accepts template environment variables `INPUT_DIR` and `OUTPUT_CSV`, with defaults `/data/images` and `/out/predictions.csv`. For a small review run, set `GAUGE_OVERLAY_DIR` to save each cropped dial with keypoints, needle, OCR text, and predicted pressure. `GAUGE_THREADS` defaults to four and accepts one through four. `GAUGE_TRACE` records JSON Lines with status, recognized text, and milliseconds by stage. `--trace` passes those measurements to the evaluator. `--predictions` and `--seconds` can score an existing CSV and report its measured wall time. A wrong row without a trace category is counted as `unattributed`.

```json
{"filename":"gauge.jpg","stages_ms":{"decode":3.4,"detection":81.2,"ocr":32.1},"error_category":"unit"}
```

## Run offline on Linux ARM64

The official build and runtime contract is documented in the course template. These commands build from the template directory, fetch and verify the pinned assets at build time, and run with the grader's offline container flags. Choose an empty output directory and use paths accessible to the Docker engine.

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

The reader uses the released MV2NPP pose graph and PP-OCRv6 Tiny text detection and recognition on ONNX Runtime CPU. Pillow and OpenCV handle decoding, crops, and geometry. Phase 1 uses pretrained checkpoints with no project training. `EXPERIMENTS.md` records revisions, hashes, benchmarks, and the pose export's AGPL-3.0 notice. The model card lists MIT, so review the applicable terms before distributing a model image. PaddlePaddle lists Apache-2.0 for the OCR checkpoints.

- [ETH code and checkpoint source](https://github.com/ethz-asl/analog_gauge_reader/tree/518cdfaab1e9c7cdabb1ef957e45311fe3f6a47a), [ETH MIT code license](https://github.com/ethz-asl/analog_gauge_reader/blob/main/LICENSE.md)
- [MV2NPP pose model card](https://huggingface.co/uhyon/mv2npp-gauge-pose), [Ultralytics licensing terms](https://www.ultralytics.com/license)
- [PaddleOCR Tiny detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx), [PaddleOCR Tiny recognizer](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx)

See [PLAN.md](PLAN.md) for implementation order, [EXPERIMENTS.md](EXPERIMENTS.md) for measured results and course ambiguities, and [AGENTS.md](AGENTS.md) for the persistent project requirements.
