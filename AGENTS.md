# Analog pressure gauge project instructions

The professor's `final_project_instructions.pdf` and the original `template-aidl-final-exam-main/README.md` and `scripts/` are the reference for the course contract. Read `PLAN.md` for the current phase and `EXPERIMENTS.md` for measured results. Phase 0 is the inspection, template baseline, and validation setup. Begin recognition changes when the user moves the project to Phase 1.

## Evaluation and deployment

- Read every input file in the flat JPEG directory. Write one finite `filename,min_pa,max_pa,value_pa` row for each original basename. Preserve the environment overrides `INPUT_DIR` and `OUTPUT_CSV` and their defaults `/data/images` and `/out/predictions.csv`.
- Output dial range endpoints and indicated pressure in Pa gauge pressure. Represent vacuum with negative values. Follow the course conversion constants and handle different ring scales, positive minima, and the actual scale sweep. Honor EXIF orientation before computing image coordinates.
- Keep the course scorer and packaging behavior as distributed. Public accuracy uses the inclusive 5% threshold on all three errors, each divided by the labelled full scale. Use the official score as the primary accuracy metric. Log separate endpoint and current-value metrics and attributable errors when available.
- Target Linux ARM64 on a Raspberry Pi 5 with four Cortex-A76 cores, 8 GB board RAM, and 16 KB Linux pages. The 30 min build may use the network. The 120 min run must complete offline with all libraries and models in the image. Time includes startup, image decoding, model loading, inference, and CSV output.
- Keep validation and training dependencies outside the deployment dependency list. Pin model versions and hashes, record sources and license requirements, and include build instructions and source for custom native components. Keep the submission root at `template-aidl-final-exam-main/`.

## Validation and development

- Use `validation/split_v1.csv` as the fixed split for the supplied public data. Keep each visible gauge or source-photo group together. Fit on train, compare and tune on dev, and evaluate holdout after freezing the candidate. Any later grouping correction needs evidence and a recorded split version.
- Use labels only for training, stratification, and local evaluation. Keep duplicate hashes and group manifests in validation tools. Inference uses image content, with no filename lookup, label lookup, image fingerprint matching, or hidden evaluation data.
- Keep the original images and label CSV intact. Log suspected annotation issues and retain the official denominator. Keep course data, private derivations, and benchmark outputs outside Git and the submission archive.
- Compare model changes using the frozen dev split and record versions, command, thread counts, stage timing, and host. Specify which numbers came from the Raspberry Pi, a VM, the Mac, or a published benchmark. Check accuracy after every export or optimization that changes outputs.
- Prefer simple, testable stages for decoding, geometry, OCR, calibration, and writing. Reuse the existing entry point and preserve its one-row-per-image behavior through per-image failures.
