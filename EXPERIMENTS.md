# Experiments

## 2026-12-06 — Phase 0 reference run

### Course contract

The brief, original template README, Dockerfile, predictor, local runner, scorer, and packer were inspected. The brief's page 26 and the scorer use the inclusive 5% full-scale rule on each of the three values. The denominator is the official label maximum minus minimum. The three values must come from one dial scale and be expressed as gauge pressure in Pa. Every image receives one row, including on a read failure. The scorer accepts the first valid row for each expected basename and counts missing predictions as incorrect. The wrapper also checks for extra, malformed, or duplicate rows and the 4 MB CSV limit.

The grader builds for `linux/arm64` within 30 min and allows networking during build. It runs the image offline with four CPUs, an 8 GB/no-swap limit, and a 120 min cap. The original README specifies a Cortex-A76 Raspberry Pi 5, Debian 13, Linux 6.18, and 16 KB pages. The OS uses part of the board's memory. The CPU provides NEON, dot product and FP16. The official time includes container startup, the model load, JPEG decoding, and CSV writing. The archive may be at most 2 GB compressed, 8 GB extracted, and 200,000 files, with `Dockerfile` at the root or under one enclosing directory. The local runner leaves out the grader's `nofile` setting and uses whole-second wall timing.

The public leaderboard orders the most recent completed result by accuracy, then time per image. The brief's page 34 defers the final tolerance, accuracy/time weights, and which submission counts. The original README also defers weights and selection. Week 16 is the published evaluation window. These materials provide the public rule and no later announcement. Other TA questions are which scale to prefer on dual dials whose converted endpoints differ, which endpoint to use when the last tick is unnumbered, and whether the instructor's five demo label exclusions have a published list. [Course brief](final_project_instructions.pdf), [template specification](template-aidl-final-exam-main/README.md), [official scorer](template-aidl-final-exam-main/scripts/score.py)

### Development and deployment checks

| Check | Observed |
|---|---|
| Mac | Apple M4 Pro (Mac16,8), macOS 26.5.2, 12 logical CPUs, 24 GiB RAM |
| Python | Homebrew Python 3.14.6, bundled Python 3.12.16, existing course venv on Python 3.12.14. Project `.venv-validation` uses Python 3.12.14, Pillow 13.0.0, and NumPy 2.3.5. |
| MPS | PyTorch 2.14.0 ran a forward/backward smoke test on Metal with gradient `[0, 2, 4, 6]`. The sandboxed process reported MPS unavailable. |
| Docker | OrbStack 29.4.0, native-architecture Linux ARM64 VM, 4 KB guest pages. The Mac reports 16 KB pages. |
| Base image | Built unmodified `python:3.12-slim` Dockerfile. Pulled base index `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`. |
| Original local runner | Ran from a scratch copy with a link to the public data. Its output matched the native CSV byte for byte and scored 23/506. |
| Original packer | Produced a 13 KB test archive from a scratch copy. It included top-level `Dockerfile` and the official scripts. A dummy public-data folder and `dataset/` were excluded. |

The offline ARM64 template run used the exact grader limits, read-only image mount, and original container entry point. It exited 0, with no OOM kill and a byte-identical CSV to the native run. Linux ONNX Runtime and NumPy also loaded in the offline VM. The smoke test inspected their ELF load segments. All inspected segments reported `p_align=65536` and matching offset/address modulo 16 KB. Native Linux 16 KB execution, Pi latency, sustained thermal performance, and full pipeline memory still require a board run.

### Public dataset audit

All 506 JPEGs were decoded and inspected visually in EXIF-corrected contact sheets. The BOM CSV has 506 unique rows with exact image coverage, finite values, positive full-scale spans, and all readings inside the labelled endpoints.

| Property | Measured from local files |
|---|---|
| JPEG bytes | 128,429,461 (128.43 MB) |
| Short side | 247 to 3,083 px, median 720 px |
| Long side | 309 to 4,500 px, median 960 px |
| EXIF orientation | 489 absent, 16 normal, 1 requires 90° rotation |
| Minima | 477 zero, 22 positive, 7 negative |
| Fully negative label range | 1 image |
| Current reading equals minimum | 131/506 (25.9%) |
| Exact numeric ranges / maxima | 101 / 96 |
| Most common maxima | 1,000,000 Pa (59), 600,000 Pa (42), 1,600,000 Pa (41) |
| Coverage of the 20 most frequent maxima | 335/506 (66.2%) |
| Labelled full-scale span | 392.266 to 250,000,000 Pa, median 1,101,580.5 Pa |

The lecture's 99 maxima and 65% top-20 coverage are slide figures. The table uses the supplied CSV. Unit frequencies in the brief are reference figures. The CSV encodes Pa only, so an exact source-unit inventory requires image annotations. Close review showed similar-looking MPa and kPa faces, compound signs and colored zones, two concentric scales, tails that can be mistaken for the pointer, close and distant views, steep tilt, glare, and small gauges embedded in pipework. Original-resolution text crops and endpoint-aware fitting deserve priority. [Course brief](final_project_instructions.pdf)

### Duplicate control and frozen split

SHA-256 on file bytes and EXIF-normalized RGB pixels found the same 15 disjoint pairs as the course README. Eight pairs differ in at least one label, including one pair whose two annotations assign different minima. The official run retains both rows. Several series share the same background and dial with a visibly different needle location, such as 0001/0123 and the 0005/0127/0281/0343–0345/0453–0454 group. One source photo appears as both a wider view and a tighter crop in 0228/0272.

The reproducible audit compares 32×32 RGB thumbnails. It screens broadly for similar compositions and joins close matches, including matches that pass after trimming the most changed quarter of tiles. EXIF-corrected OpenCV 4.13 SIFT matches and homography inliers between representative images helped find additional views and dial families. The final manifest replays 13 reviewed visual links from `validation/related_gauges.csv`, including one shared acquisition setup with two different gauges. The grouping identifies known related photos and dial designs. Physical identity is sometimes unknowable from image pixels, particularly when an instrument is photographed from a different viewpoint with little shared background.

| Partition | Images | Groups | Negative minimum | Positive minimum | Current at minimum |
|---|---:|---:|---:|---:|---:|
| Train | 304 | 133 | 5 | 13 | 82 |
| Dev | 105 | 44 | 1 | 6 | 22 |
| Holdout | 97 | 44 | 1 | 3 | 27 |

There are 221 groups overall, with 135 singletons and 86 multi-image groups. The largest has eight photos. Seed `20261206` and the target 60/20/20 group allocation were chosen before model evaluation. The split selection matches broad span buckets, minimum signs, and readings at minimum using group totals. No group spans partitions. The fully negative labelled range is in dev. The few negative and positive-minimum samples make subgroup performance uncertain, especially on holdout.

| Input or generated record | SHA-256 |
|---|---|
| Public label CSV | `e34504c814cba82cc224514b721c685831cf92b2fe9b21e1662d3f44f6118df8` |
| JPEG inventory (sorted filenames and file SHA-256 values) | `05a75ce73a5f551f7a368259b99d2ceb916099842c3b4a69a2be7f598ac97f07` |
| `validation/split_v1.csv` | `ca7f5ee360133d6c704e24f46acb4f430524f43425dc6ebbf4f35e42bdb8a6dd` |
| Original `scripts/score.py` | `f73be87ecd7ff6eb03d8c81bdcafce3f279d3ac18a322bd7b7d3ddb0c60ab9fd` |

### Measured template accuracy and latency

The unchanged `predict.py` returns `(0, 1_000_000, 0)` Pa for every file. The official public scorer reported 23/506 (4.55%) on macOS and in the offline ARM64 baseline container. Each CSV had 506 valid rows, 16,225 bytes, and zero missing, malformed, unknown, or repeated rows.

On the frozen dev split, the same constant scored 1/105 (0.95%). The separate 5% pass counts were 104 minimum, 12 maximum, and 24 current. The full-set score and dev score are separate reference runs with different sample mixes.

| Output | Within 2% full scale | Within 5% full scale | Median absolute error (% full scale) |
|---|---:|---:|---:|
| `min_pa` | 477/506 (94.3%) | 496/506 (98.0%) | 0.00% |
| `max_pa` | 70/506 (13.8%) | 86/506 (17.0%) | 63.74% |
| `value_pa` | 135/506 (26.7%) | 148/506 (29.2%) | 23.43% |

Maximum and current both missed on 288 images while minimum passed. Maximum alone missed on 122. Current alone missed on 63. Only two of the 375 images where current differs from the minimum passed all three. All 29 images with nonzero minima failed the joint metric. These errors characterize the constant default. Stage attribution becomes meaningful when the image-reading stages run.

| Measurement | Wall time for 506 | Time per image |
|---|---:|---:|
| Mac, five fresh Python 3.12 processes, median | 20.76 ms | 0.041 ms |
| OrbStack ARM64, Docker-reported start to finish | 58.06 ms | 0.115 ms |

The template timings cover startup, directory enumeration, and constant CSV writing. `artifacts/phase0-host-baseline/`, `artifacts/phase0-docker-baseline/`, and `artifacts/phase0-dev-baseline/` hold official scorer text and wrapper reports. The separately distributed demo is absent from the local files. Page 27 reports about 26% joint accuracy and 7–8 s/image on the Pi. The slide's separate current-value analysis uses 501 images after five exclusions and reports 50% within 5%, with 125 failures to read the unit and 19 failures to read the dial. These are course-reported results. At the reported demo speed, 5,000 images would take about 9.7–11.1 hours if throughput stayed constant. The assignment budget allows about 1.44 s/image at 5,000 images, including startup. [Course brief](final_project_instructions.pdf), [template predictor](template-aidl-final-exam-main/predict.py)

### Pretrained model checks

| Candidate | Availability and cost | Accuracy evidence and first use |
|---|---|---|
| **ETH Analog Gauge Reader** | Downloaded and SHA-verified the three Git LFS checkpoints. YOLOv8n detector 6.24 MB, YOLOv8n needle segmenter 6.77 MB, DINOv2-based notch checkpoint 88.37 MB. The upstream Poetry file pins an x86-64 CPython 3.8 MMCV wheel along with Torch 2.0 and legacy MMOCR. Use the two small stages as an export candidate and consider the notch network only if needed. | The paper reports 1.15% and 0.77% mean relative reading error for front and angled images conditional on OCR success. It reports OCR stage failure rates of 40% and 57.5% for those sets. The ETH framework source is MIT. The gauge weights depend on Ultralytics model provenance, and the DINOv2 model has separate Apache-2.0 terms. [ETH paper](https://arxiv.org/pdf/2404.08785), [checkpoints](https://github.com/ethz-asl/analog_gauge_reader/tree/main/models), [dependency specification](https://github.com/ethz-asl/analog_gauge_reader/blob/main/pyproject.toml), [ETH license](https://github.com/ethz-asl/analog_gauge_reader/blob/main/LICENSE.md), [DINOv2 license](https://huggingface.co/facebook/dinov2-small) |
| **MV2NPP gauge pose v5b** | 39.19 MB ONNX, fixed 640×640, one gauge class, seven keypoints. Raw output shape `1×26×8400`; implement decoding, NMS, crop scaling, calibration, and a fallback for weak points. The card says MIT and the downloaded graph metadata explicitly names AGPL-3.0. Follow the applicable terms before redistribution. | Authors report 89% coverage and 75% within 2% full scale over 262 MeterFL photos with the scale given for the ONNX route. Its single-needle clockwise design and stated limitations on dual rings, rotation, and blur need checking on dev. The model is the quickest initial geometry probe because its ONNX export runs today. [Model card](https://huggingface.co/uhyon/mv2npp-gauge-pose), [authors' reader](https://github.com/uhyon/mv2npp-gauge-reading), [Ultralytics terms](https://www.ultralytics.com/license) |
| **PP-OCRv6 Tiny** | Author-supplied Apache-2.0 ONNX detector 1.78 MB and recognizer 4.46 MB. Bundle the preprocessing and vocabulary from `inference.yml`. The recognizer uses a 48 px input height and exported output has 6,906 classes. | Published OCR benchmarks use general text. Validate unit and numeric crops on dev, including decimal signs, `kgf/cm²`, `MPa`, and `mbar`. Start with these models for text. Evaluate a recognizer-only path when dial geometry can propose reliable text crops. [Tiny detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx), [Tiny recognizer](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx) |
| **Open Gauge Reader v1.6** | Project releases Apache-2.0 code and heads. The current variant uses the separate 256M-parameter SmolVLM base downloaded by the upstream runner. Consider for local comparison or distillation if it adds useful coverage. | Authors report 43.0% within 5% on the first 600 RPM-10K test images for the value-reading task. Local Pi cost and the course joint metric are unmeasured. [Upstream results and licensing](https://github.com/denys-cherniavskyi/open-gauge-reader) |

The preferred first comparison is MV2NPP geometry with Tiny OCR versus ETH's real-image-trained detector and needle segmenter with the same OCR and calibration. The model pair needs public dev accuracy and Pi timing before final selection. Start with ONNX Runtime CPU, since the published exports and Linux ARM64 CPython 3.12 wheel ran under OrbStack. Consider ncnn or LiteRT/XNNPACK after profiling a representative Pi run. [ONNX Runtime ARM64 wheel](https://pypi.org/project/onnxruntime/1.23.2/#onnxruntime-1.23.2-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl), [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html), [ncnn](https://github.com/Tencent/ncnn), [LiteRT](https://ai.google.dev/edge/litert)

As a compute reference, Ultralytics lists 8.7 GFLOPs for stock YOLOv8n detection and 12.0 GFLOPs for stock YOLOv8n segmentation at 640 px. Those figures describe the COCO models. The ETH single-class exports and end-to-end Pi times remain to be measured. [Ultralytics YOLOv8 model tables](https://docs.ultralytics.com/models/yolov8/#performance-metrics)

Model weights were fetched into temporary storage. Fetch the exact revisions below for later experiments. ETH binaries are retrieved using Git LFS or the pinned `media.githubusercontent.com/media/ethz-asl/analog_gauge_reader/<revision>/models/<file>` path. Hugging Face binaries and YAML use the respective model page's **Files and versions** at the given revision.

| Asset | Revision | SHA-256 |
|---|---|---|
| ETH `gauge_detection_model.pt` | `518cdfaab1e9c7cdabb1ef957e45311fe3f6a47a` | `eb496ed0c007b890fe7d26da69a777076cb8f28f0166f2a5905e971d85d15db8` |
| ETH `segmentation_model.pt` | `518cdfaab1e9c7cdabb1ef957e45311fe3f6a47a` | `28efb6aa2ebd9032b55ed29636c937b6410c869e3775435bde2c2ac167536cbf` |
| ETH `key_point_model.pt` | `518cdfaab1e9c7cdabb1ef957e45311fe3f6a47a` | `5004c140817c2f32bf96c4e273783c79f9296e302fb7c689428e5688b5260ceb` |
| MV2NPP `best.onnx` | `f35311d3d839c346ac12fb73aa34048c44df9741` | `b4f6583ddf25f5b67fb8e006704ed7a0e5eeeadd8c0430db83f21ceef27c945b` |
| Tiny detection `inference.onnx` | `2ba1506c0380b8f0b03dd142459aac66d4421f6c` | `193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8` |
| Tiny recognition `inference.onnx` | `2612ab37152ae0a677521bae4e1e3d4fb4cf7c30` | `9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6` |

### Measured graph latency

The zero-tensor probe used ONNX Runtime 1.23.2 CPU, one inter-op thread, three warm-ups, and 20 timed calls. The following times are medians in milliseconds for a single graph call on the local M4 Pro. They exclude JPEG decoding, crop transforms, handling multiple text boxes, and postprocessing. Full-model accuracy and Pi cost remain unmeasured. The two JSONL reports under `artifacts/` include p95 and session load times.

| Graph and probe input | macOS, 1 thread | macOS, 4 threads | OrbStack Linux ARM64, 1 thread | OrbStack Linux ARM64, 4 threads |
|---|---:|---:|---:|---:|
| MV2NPP, `1×3×640×640` | 220.58 | 66.10 | 233.02 | 70.92 |
| Tiny text detection, `1×3×640×640` | 47.28 | 15.64 | 52.01 | 17.37 |
| Tiny text recognition, `1×3×48×320` | 4.29 | 1.52 | 5.19 | 1.78 |

To reproduce one graph test, install `numpy==2.3.5` and `onnxruntime==1.23.2` in a development environment and run the probe with the relevant shape. The Linux probe image used the same Python 3.12 ARM64 base as the template, installed these wheels at build time, and mounted the weights read-only during the offline run.

```sh
python validation/probe_onnx.py /path/to/best.onnx --shape 1 3 640 640 --threads 4
```
