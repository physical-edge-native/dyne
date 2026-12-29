"""Runs an ONNX model with ONNX Runtime for `dyne sn-diagnose --run-with` (issue #561).

    dyne sn-diagnose model.onnx ... --run-with "python -m dyne_export.serve model.onnx"

The first line written describes the inputs and outputs. Then every sample read from the standard input (all input
numbers, one tensor after the other, as 64-bit little-endian floating point) is answered with all output numbers in the
same form, until the standard input ends. A model with a `ScatterND` that adds is run with one thread, whatever
`--threads` says, since ONNX Runtime 1.29.0 loses terms with more (`dyne_export.reference.threads_for`); it is said on
the standard error. `serve` does the same for any function, for models that are not ONNX files.

Written by an AI assistant (Claude Code), 2026-12-29.
"""

import argparse
import json
import math
import sys

import numpy as np

from . import reference


def serve(inputs, outputs, run):
    """`inputs` and `outputs`: `(name, shape, type)` of every tensor (a NumPy type); `run(list of arrays)` gives the list
    of output arrays."""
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
        for y in run(given):
            out.write(np.asarray(y).astype("<f8").tobytes())
        out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--threads", type=int, default=0, help="threads of ONNX Runtime (0: all; the result can depend on it); a model with a ScatterND that adds gets one")
    args = parser.parse_args()
    import onnxruntime as ort

    options = ort.SessionOptions()
    threads = reference.threads_for(args.model, args.threads)
    if threads != args.threads:
        print("one thread: the model has a ScatterND with a reduction, of which ONNX Runtime loses terms with several", file=sys.stderr)
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    session = ort.InferenceSession(args.model, options, providers=["CPUExecutionProvider"])
    kinds = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}

    def ports(tensors):
        for t in tensors:
            if not all(isinstance(d, int) for d in t.shape):
                sys.exit(f"{t.name}: the shape {t.shape} is open")
        return [(t.name, t.shape, kinds[t.type]) for t in tensors]

    names = [t.name for t in session.get_inputs()]
    serve(ports(session.get_inputs()), ports(session.get_outputs()), lambda x: session.run(None, dict(zip(names, x))))


if __name__ == "__main__":
    main()
