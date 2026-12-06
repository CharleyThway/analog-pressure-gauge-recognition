# Implementation roadmap

Prioritize the official three-value pass rate on independent gauge groups. Phase 1 is complete through frozen dev scoring and a Mac-hosted offline ARM64 run. Native Pi results and the final grading announcement are open. Time estimates are focused engineering time and exclude course queue time.

## Phase 0 — Reference and evaluation

- [x] Read the brief and audit the unmodified course template, scripts, full public dataset, and labels.
- [x] Verify Apple MPS, the Linux ARM64 Docker environment, the constant CSV baseline, and the original pack script.
- [x] Freeze the group-aware split, record label caveats, and probe public model availability and ONNX execution.

## Phase 1 — Working pretrained reader

- [x] Run the pinned MV2NPP pose and PP-OCRv6 Tiny graphs through the template entry point. Fit a scale to original-resolution crops and return finite Pa readings for every image.
- [x] Review overlays on a 15-image dev pilot and fix dual-ring unit assignment and weak OCR on tilted dials.
- [x] Score all 105 frozen dev images. Record CSV coverage, per-value accuracy, and stage latency on macOS and offline ARM64 Docker. Rebuild from an archive created by the course packer.

Treat 66/105 (62.86%) as the Phase 1 dev reference. The pose graph supplies detection and needle landmarks in one pass. Compare ETH YOLOv8n detection and needle segmentation once there is an ARM64-compatible export or the error analysis shows a need for a separate needle fallback.

## Phase 2 — Unit and range accuracy

Budget 4–8 hours. Rank errors with correct crops and needles first. Decode OCR crops at original gauge resolution, batch character crops, and normalize units, signs, decimal points, and scale multipliers. Use position and progression around the arc to reject serial numbers, dates, and accuracy classes. Fit each scale ring independently with robust angular regression. Estimate the endpoints from the observed first and last ticks and the fitted progression. Score soft standard-range priors alongside unconstrained, nonstandard ranges.

Apply the course factors for Pa, kPa, MPa, bar, mbar, psi, kgf/cm², mercury and water column units. Preserve the sign and use the same ring and factor for all three outputs. When two rings agree after conversion, prefer the better-supported reading. Route plausible compound, vacuum, and positive-minimum ranges through dev review. Use an alternate crop or recognizer only where the traces show clear gains. Log the joint score and range, unit, and endpoint failure counts for each change.

## Phase 3 — Geometry and fallback

Budget 3–6 hours. Compare raw angles against an affine ellipse correction when dial geometry supports it. Use a projective correction only with reliable correspondences and keep the unwarped candidate when perspective evidence is weak. Fit the circular arc with explicit wraparound and direction, use the pivot to resolve tip versus counterweight, and check for a stop pin at the minimum. Reconcile the pose and needle mask on difficult crops. Cap retries for tiny dials, strong tilt, or poor text. Return one finite triplet for every image, including decode and inference failures. Test candidate thresholds on dev.

## Phase 4 — Targeted training when justified

Start only after dev attribution isolates a recurring issue. A compact unit classifier or needle heatmap model is the first small training experiment, depending on the larger error category. Generate varied dial designs with exact units, endpoints, tick positions, and needle locations. Include variants of perspective, cropping, glare, reflections, resolution, needle type, dual rings, and stop pins. Keep source photographs and synthetic template families out of the opposite split. Train on train plus licensed, de-duplicated outside data, select on dev, and log the generator seed, sources, and weight hashes. Reserve a working pretrained-only run as a fallback if training gives no clear dev gain.

## Phase 5 — Pi CPU optimization

Run a course-board smoke test as soon as a valid reader exists. Inspect session load time, RSS, thermal behavior, throughput, and median/p95 for decode, detection, crop or warp, needle, OCR detection, OCR transcription, calibration, and CSV. Compare one worker with four inference threads, two workers with two each, and four workers with one each. Cap OpenCV and other native thread pools to avoid oversubscription. Keep the highest text detail for small gauges, reduce detector resolution or use reduced JPEG decoding only after measuring dev recall, and test INT8 or ncnn/LiteRT only against the measured bottleneck. Use readable logs and bounded queue depth.

At 5,000 images the time limit implies about 1.44 s/image inclusive of startup. Target 1.0 s/image or faster on the Pi as a development margin for retries, high-resolution inputs, and heat. Use measured board timings and repeat enough work to observe sustained throughput. Preserve recognition accuracy when choosing an optimization.

## Phase 6 — Freeze and package

Lock the checkpoint, preprocessing, thresholds, and commit. Run holdout once for the frozen candidate and report all-three accuracy alongside separate values. Confirm a clean native Pi build within 30 min and an offline run with the class limits. Check real 16 KB page compatibility for every native dependency, file coverage, finite values, exit 0, archive content and size, and no network or model cache dependencies at runtime. Preserve the code and conversion/build recipes and record the final container and archive hashes. Allow time for the leaderboard queue and the 4/day submission limit. Confirm the final submission selection and grading rules from the course announcement.
