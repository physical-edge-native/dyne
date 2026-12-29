"""Runs an ONNX model with ONNX Runtime for `dyne sn-diagnose --run-with` (issue #561).

    dyne sn-diagnose model.onnx ... --run-with "python -m dyne_export.serve model.onnx"

The first line written describes the inputs and outputs. Then every sample read from the standard input (all input
numbers, one tensor after the other, as 64-bit little-endian floating point) is answered with all output numbers in the
same form, until the standard input ends. `serve` does the same for any function, for models that are not ONNX files.

**Threads.** With several threads ONNX Runtime (1.29.0) adds into the same rows of a `ScatterND` with addition at the same
time and loses terms: the same input gives other outputs every time, far beyond rounding. A model with that operator is
run with one thread.

Written by an AI assistant (Claude Code), 2026-12-29.
"""

import argparse
import hashlib
import json
import math
import mmap
import os
import sys

import numpy as np


def serve(inputs, outputs, run, keep=None):
    """`inputs` and `outputs`: `(name, shape, type)` of every tensor (a NumPy type); `run(list of arrays)` gives the list
    of output arrays. `keep`: a folder in which every answer is kept under the hash of its sample, so that a long measurement
    that was stopped goes on where it was; it belongs to one model."""
    size = [math.prod(shape) for _, shape, _ in inputs]
    out = sys.stdout.buffer
    port = lambda p: {"name": p[0], "elements": math.prod(p[1]), "whole": np.issubdtype(np.dtype(p[2]), np.integer)}
    out.write((json.dumps({"inputs": [port(p) for p in inputs], "outputs": [port(p) for p in outputs]}) + "\n").encode())
    out.flush()
    while True:
        data = sys.stdin.buffer.read(8 * sum(size))
        if len(data) < 8 * sum(size):
            return
        x, at, given = np.frombuffer(data, "<f8"), 0, []
        for (_, shape, kind), n in zip(inputs, size):
            given.append(x[at:at + n].astype(kind).reshape(shape))
            at += n
        kept = keep and os.path.join(keep, hashlib.sha256(data).hexdigest() + ".npz")
        if kept and os.path.exists(kept):
            with np.load(kept) as f:
                answer = [f[f"arr_{k}"] for k in range(len(outputs))]
        else:
            answer = [np.asarray(y) for y in run(given)]
            if kept:
                # under its name only when it is whole
                np.savez(kept + ".part.npz", *answer)
                os.replace(kept + ".part.npz", kept)
        for y in answer:
            out.write(y.astype("<f8").tobytes())
        out.flush()


def adds_by_scatter(path):
    """Whether the model may have a `ScatterND` with a reduction, anywhere in it (also in a branch, a loop or a function): looked up
    in the bytes of the file, so it can say yes once too often and then costs time only."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as text:
        return text.find(b"ScatterND") >= 0 and text.find(b"reduction") >= 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--threads", type=int, default=0, help="threads of ONNX Runtime (0: all; the result can depend on it)")
    parser.add_argument("--keep", help="a folder to keep every answer in: a stopped measurement goes on where it was")
    args = parser.parse_args()
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads if args.threads == 1 or not adds_by_scatter(args.model) else 1
    # memory is given back after every run: a large model needs less at its peak
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False
    options.log_severity_level = 3
    session = ort.InferenceSession(args.model, options, providers=["CPUExecutionProvider"])
    kinds = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}

    def ports(tensors):
        for t in tensors:
            if not all(isinstance(d, int) for d in t.shape):
                sys.exit(f"{t.name}: the shape {t.shape} is open")
        return [(t.name, t.shape, kinds[t.type]) for t in tensors]

    names = [t.name for t in session.get_inputs()]
    serve(ports(session.get_inputs()), ports(session.get_outputs()), lambda x: session.run(None, dict(zip(names, x))), args.keep)


if __name__ == "__main__":
    main()
