"""Runs one fallback block of a model with ONNX Runtime (crates/dyne-split/src/fallback_ort.rs calls this).

    python3 -I -c <this text> MODEL WORK N_INPUTS INPUT... OUTPUT...

Cuts the nodes between the values INPUT... and OUTPUT... out of MODEL (onnx.utils.extract_model), runs them
on the tensors WORK/in_<k>.pb with ONNX Runtime (CPU, one thread, graph optimisations off) and writes
WORK/out_<k>.pb. Prints one line: the versions of onnx and onnxruntime.

Needs numpy, onnx and onnxruntime. Written by an AI assistant (Claude Code), 2026-12-27.
"""
import os
import sys


def main():
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    model, work, n_in = sys.argv[1], sys.argv[2], int(sys.argv[3])
    inputs, outputs = sys.argv[4:4 + n_in], sys.argv[4 + n_in:]
    part = os.path.join(work, 'block.onnx')
    onnx.utils.extract_model(model, part, inputs, outputs, check_model=False)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # one thread: with more, ONNX Runtime 1.29.0 loses terms of a ScatterND with a reduction
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(part, options, providers=['CPUExecutionProvider'])
    feed = {}
    for k, name in enumerate(inputs):
        with open(os.path.join(work, f'in_{k}.pb'), 'rb') as f:
            t = onnx.TensorProto()
            t.ParseFromString(f.read())
        feed[name] = numpy_helper.to_array(t)
    for k, value in enumerate(session.run(outputs, feed)):
        with open(os.path.join(work, f'out_{k}.pb'), 'wb') as f:
            f.write(numpy_helper.from_array(value, outputs[k]).SerializeToString())
    print(f'onnx {onnx.__version__} onnxruntime {ort.__version__}')


main()
