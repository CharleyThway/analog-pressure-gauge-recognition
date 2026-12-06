#!/usr/bin/env python
"""Write one gauge-pressure CSV row per input image, including read failures."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

DEFAULT = (0.0, 1_000_000.0, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constant", action="store_true", help="Run the original Phase 0 constant reference")
    args = parser.parse_args()
    source = Path(os.environ.get("INPUT_DIR", "/data/images"))
    output = Path(os.environ.get("OUTPUT_CSV", "/out/predictions.csv"))
    files = sorted(p for p in source.iterdir() if p.is_file())
    output.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    reader = None
    if not args.constant and files:
        from gauge_reader import GaugeReader

        default_models = Path(__file__).resolve().parent / "models"
        models = Path(os.environ.get("GAUGE_MODEL_DIR", default_models))
        threads = max(1, min(4, int(os.environ.get("GAUGE_THREADS", "4"))))
        reader = GaugeReader(models, threads)
        print(f"Loaded pretrained graphs in {perf_counter() - started:.3f}s ({threads} CPU threads)", flush=True)

    overlay_dir = os.environ.get("GAUGE_OVERLAY_DIR")
    if overlay_dir:
        Path(overlay_dir).mkdir(parents=True, exist_ok=True)
    trace_path = os.environ.get("GAUGE_TRACE")
    if trace_path:
        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
    statuses = Counter()
    with ExitStack() as stack:
        handle = stack.enter_context(output.open("w", newline="", encoding="utf-8"))
        trace_file = stack.enter_context(Path(trace_path).open("w", encoding="utf-8")) if trace_path else None
        writer = csv.writer(handle)
        writer.writerow(["filename", "min_pa", "max_pa", "value_pa"])
        for k, path in enumerate(files, 1):
            trace = {"filename": path.name, "stages_ms": {}, "status": "constant"}
            overlay = Path(overlay_dir) / f"{path.name}.png" if overlay_dir else None
            try:
                values = reader.read(path, trace, overlay) if reader else DEFAULT
                low, high, value = values
                if not all(map(math.isfinite, values)) or not low <= value <= high or low == high:
                    raise ValueError("invalid pressure triplet")
            except Exception as error:
                print(f"{path.name}: {type(error).__name__}: {error}", file=sys.stderr)
                values = DEFAULT
                trace.update(status="error", error_category=trace.get("error_category") or "other", error=str(error))
            tick = perf_counter()
            writer.writerow([path.name, *(f"{value:.10g}" for value in values)])
            handle.flush()
            trace["stages_ms"]["csv"] = (perf_counter() - tick) * 1000
            statuses[trace["status"]] += 1
            if trace_file:
                trace_file.write(json.dumps({**trace, "values_pa": values}, ensure_ascii=False) + "\n")
            if k % 10 == 0 or k == len(files):
                print(f"{k}/{len(files)}  {perf_counter() - started:.0f}s", flush=True)
    print(f"{len(files)}장, {perf_counter() - started:.2f}초 -> {output} ({dict(statuses)})")


if __name__ == "__main__":
    main()
