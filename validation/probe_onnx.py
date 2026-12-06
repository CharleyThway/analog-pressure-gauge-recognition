"""Time one public ONNX graph on the CPU with synthetic input."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--shape", nargs=4, type=int, required=True, metavar=("N", "C", "H", "W"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if min(args.threads, args.repeat, *args.shape) < 1:
        parser.error("Shape, threads, and repeat count must be positive")

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    started = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    load_ms = 1000 * (time.perf_counter() - started)
    (model_input,) = session.get_inputs()
    data = {model_input.name: np.zeros(args.shape, dtype=np.float32)}
    for _ in range(3):
        outputs = session.run(None, data)
    if not all(np.isfinite(output).all() for output in outputs):
        raise ValueError("Nonfinite model output on the zero tensor")

    latencies = []
    for _ in range(args.repeat):
        started = time.perf_counter()
        session.run(None, data)
        latencies.append(1000 * (time.perf_counter() - started))
    print(json.dumps({
        "model": args.model.name,
        "os": platform.system(), "machine": platform.machine(), "page_size": os.sysconf("SC_PAGE_SIZE"),
        "onnxruntime": ort.__version__, "threads": args.threads,
        "graph_input_shape": model_input.shape, "probe_shape": args.shape,
        "output_shapes": [list(output.shape) for output in outputs],
        "load_ms": round(load_ms, 2),
        "median_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1], 2),
        "timed_runs": args.repeat,
    }))


if __name__ == "__main__":
    main()
