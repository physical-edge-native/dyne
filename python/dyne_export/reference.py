#!/usr/bin/env python3
"""Reference outputs of a whole ONNX model from ONNX Runtime, and the rule they are compared by (issue #561).

Run from the directory `python/` of the repository (or with it on PYTHONPATH):

    python -m dyne_export.reference run MODEL.onnx --out DIR
                                             [--input FILE.pb]... [--seed N] [--shape NAME=1,3,224,224]...
                                             [--int-range NAME=LOW,HIGH]... [--any-version]
    python -m dyne_export.reference compare --got FILE.pb... --expected FILE.pb... [--factor 1e-4]
    python -m dyne_export.reference selftest [--out DIR] [--run-bin PATH/dyne-onnx-run] [--require-ort]

run: evaluates the model with ONNX Runtime and writes, to DIR, the inputs it used (input_0.pb, ...), the outputs
(output_0.pb, ...) and reference.json. The tensors are in ONNX's serialised form, the form of the ONNX project's
test data, which dyne-onnx-run reads. How the reference is made:

  - ONNX Runtime of the version ORT_VERSION below; another installed version stops the command (exit status 2)
    unless --any-version is given. The version used is always written to reference.json.
  - CPU execution only (CPUExecutionProvider), graph optimisations off (ORT_DISABLE_ALL), one thread, on the
    computer that runs this script (the reference is not made under a memory limit).
  - Inputs: the --input files in the order of the model's inputs, or, for inputs without a file, values from
    --seed: floating-point inputs from a standard normal distribution, integer inputs uniform in --int-range
    (default 0,2). A dimension the model leaves open must be fixed with --shape.

compare: every element of every pair must satisfy

    |got - expected| <= factor * (1 + |expected|)        (factor 1e-4 for a whole model)

Two values that are both not-a-number, or the same infinity, are equal; a different shape fails. It prints the
largest |got - expected| / (1 + |expected|) per pair and ends with exit status 0 if all pairs pass, 1 if not.
The same rule is `Tensor::compare` in crates/dyne-split/src/onnx_run.rs (and `dyne-onnx-run --rtol F --atol F`).

selftest: checks the rule on written examples (numpy only), and, with onnx and onnxruntime installed, makes a
small dense model, runs `run` on it, compares the result with the same model evaluated by numpy in 64 bits, and,
with --run-bin, with dyne-onnx-run. Without onnxruntime that part is skipped (--require-ort makes it a failure).

Needs numpy; `run` and `compare` also need onnx, `run` needs onnxruntime. Nothing is downloaded and no model is
stored: models come from the caller.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

# The ONNX Runtime version the references are made with (maintainer's instructions, section 24.4 item 5: the
# version is fixed). Change it here, and say so in the change log, when the references are remade.
ORT_VERSION = '1.29.0'
# The factor of the rule for a whole model.
MODEL_FACTOR = 1e-4


def threads_for(model_path, wanted=1):
    """How many threads ONNX Runtime may take for a model: `wanted`, or 1 if the file has a `ScatterND` with a reduction.
    ONNX Runtime 1.29.0 divides the updates of such a node over its threads without looking whether two of them add to
    the same row, and then loses terms: with 325,000 updates into 10,242 rows in no order most runs with 2 or 4 threads
    gave wrong sums, and none with one thread (measured 2026-12-29). The names are looked for in the file's bytes, which
    needs no `onnx` package; a model that only has both words gets one thread too."""
    import mmap

    if wanted == 1 or os.path.getsize(model_path) == 0:
        return 1 if wanted == 1 else wanted
    with open(model_path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return 1 if data.find(b'ScatterND') >= 0 and data.find(b'reduction') >= 0 else wanted


def within(got, expected, factor=MODEL_FACTOR):
    """(passes, worst): whether every element satisfies |got - expected| <= factor * (1 + |expected|), and the
    largest |got - expected| / (1 + |expected|) (infinity for a different shape or a value that is not-a-number
    on one side only)."""
    import numpy as np

    got = np.asarray(got)
    expected = np.asarray(expected)
    if got.shape != expected.shape:
        return False, float('inf')
    g = got.astype(np.float64).ravel()
    e = expected.astype(np.float64).ravel()
    if g.size == 0:
        return True, 0.0
    same = (g == e) | (np.isnan(g) & np.isnan(e))
    with np.errstate(invalid='ignore', over='ignore'):
        diff = np.abs(g - e)
        bound = factor * (1.0 + np.abs(e))
        # an infinity or a not-a-number equals only itself (the bound of an infinite value would be infinite)
        ok = same | (np.isfinite(g) & np.isfinite(e) & (diff <= bound))
        ratio = np.where(same, 0.0, diff / (1.0 + np.abs(e)))
    ratio = np.where(np.isnan(ratio) | ~ok, np.where(np.isfinite(ratio), ratio, np.inf), ratio)
    return bool(ok.all()), float(ratio.max())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def load_tensor(path):
    import onnx
    from onnx import numpy_helper

    t = onnx.TensorProto()
    with open(path, 'rb') as f:
        t.ParseFromString(f.read())
    return numpy_helper.to_array(t)


def save_tensor(path, array, name=''):
    from onnx import numpy_helper

    with open(path, 'wb') as f:
        f.write(numpy_helper.from_array(array, name).SerializeToString())


def pairs(text, what):
    """'NAME=a,b' -> (NAME, [a, b]) with whole numbers."""
    name, _, values = text.partition('=')
    try:
        return name, [int(v) for v in values.split(',')]
    except ValueError:
        sys.exit(f'{what}: NAME=whole numbers separated by commas, not {text!r}')


def reference(model_path, out_dir, input_files=(), seed=1, shapes=None, int_ranges=None, any_version=False):
    """Runs the model with ONNX Runtime as the module's description says and writes inputs, outputs and
    reference.json to out_dir. Returns the record written to reference.json."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    if ort.__version__ != ORT_VERSION and not any_version:
        print(f'onnxruntime {ort.__version__} is installed and the references are made with {ORT_VERSION} '
              f'(pip install onnxruntime=={ORT_VERSION}, or --any-version)', file=sys.stderr)
        sys.exit(2)
    shapes = shapes or {}
    int_ranges = int_ranges or {}
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # (one thread: the bits do not depend on the computer, and see `threads_for`)
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model_path, sess_options=options, providers=['CPUExecutionProvider'])
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    kinds = {'tensor(float)': np.float32, 'tensor(double)': np.float64, 'tensor(int64)': np.int64, 'tensor(int32)': np.int32}
    feeds, inputs = {}, []
    for k, node in enumerate(session.get_inputs()):
        if node.type not in kinds:
            sys.exit(f'input {node.name}: type {node.type} is not one this script makes or reads')
        dtype = kinds[node.type]
        if k < len(input_files):
            value = load_tensor(input_files[k]).astype(dtype, copy=False)
        else:
            shape = shapes.get(node.name, node.shape)
            if any(not isinstance(d, int) for d in shape):
                sys.exit(f'input {node.name}: shape {node.shape} has an open dimension; give --shape {node.name}=...')
            if np.issubdtype(dtype, np.integer):
                low, high = int_ranges.get(node.name, [0, 2])
                value = rng.integers(low, high, size=shape, dtype=dtype)
            else:
                value = rng.standard_normal(size=shape).astype(dtype)
        path = os.path.join(out_dir, f'input_{k}.pb')
        save_tensor(path, value, node.name)
        feeds[node.name] = value
        inputs.append({'name': node.name, 'dtype': str(value.dtype), 'shape': list(value.shape), 'file': os.path.basename(path), 'sha256': sha256_file(path)})
    results = session.run(None, feeds)
    outputs = []
    for k, (node, value) in enumerate(zip(session.get_outputs(), results)):
        path = os.path.join(out_dir, f'output_{k}.pb')
        save_tensor(path, value, node.name)
        outputs.append({'name': node.name, 'dtype': str(value.dtype), 'shape': list(value.shape), 'file': os.path.basename(path), 'sha256': sha256_file(path)})
    record = {
        'onnxruntime': ort.__version__,
        'onnxruntime_expected': ORT_VERSION,
        'providers': session.get_providers(),
        'graph_optimization_level': 'ORT_DISABLE_ALL',
        'threads': 1,
        'onnx': onnx.__version__,
        'numpy': np.__version__,
        'python': '.'.join(str(v) for v in sys.version_info[:3]),
        'model_bytes': os.path.getsize(model_path),
        'model_sha256': sha256_file(model_path),
        'seed': seed,
        'inputs': inputs,
        'outputs': outputs,
        'rule': f'|got - expected| <= {MODEL_FACTOR:g} * (1 + |expected|)',
    }
    with open(os.path.join(out_dir, 'reference.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write('\n')
    return record


def compare_files(got, expected, factor):
    if len(got) != len(expected) or not got:
        sys.exit('compare: the same number of --got and --expected files, at least one')
    ok = True
    for g, e in zip(got, expected):
        passes, worst = within(load_tensor(g), load_tensor(e), factor)
        print(f"{g} against {e}: largest |got - expected| / (1 + |expected|) = {worst:.3e}: {'within' if passes else 'NOT within'} {factor:g}")
        ok &= passes
    return ok


def selftest(out_dir, run_bin, require_ort):
    import numpy as np

    # the rule itself: the bound is included, and it scales with the size of the expected value
    cases = [
        ([1.0, 2.0], [1.0, 2.0], True),
        ([0.0001], [0.0], True),                    # exactly at the bound of a zero
        ([0.00010001], [0.0], False),
        ([1000.1], [1000.0], True),                 # 0.1 <= 1e-4 * 1001 = 0.1001
        ([1000.1002], [1000.0], False),
        ([-5.0005], [-5.0], True),                  # the bound is 0.0006
        ([-5.0007], [-5.0], False),
        ([float('nan')], [float('nan')], True),
        ([float('nan')], [1.0], False),
        ([1.0], [float('nan')], False),
        ([float('inf')], [float('inf')], True),
        ([float('inf')], [float('-inf')], False),
        ([1.0, 2.0], [1.0], False),                 # a different shape
        ([], [], True),
    ]
    for got, expected, want in cases:
        passes, worst = within(np.array(got), np.array(expected))
        if passes != want:
            print(f'rule: got {got}, expected {expected}: {passes}, wanted {want} (worst {worst})')
            return False
    if within(np.array([1e-5]), np.array([0.0]), 1e-5)[0] is not True or within(np.array([2e-5]), np.array([0.0]), 1e-5)[0]:
        print('rule: the factor is not used')
        return False
    print(f'rule |got - expected| <= factor * (1 + |expected|): {len(cases) + 2} examples PASS')
    try:
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as e:
        print(f"reference from ONNX Runtime: {'FAIL' if require_ort else 'skipped'} ({e.name} is not installed)")
        return not require_ort

    # a small dense model in 32 bits: y = Tanh(x W1 + b1) W2' + b2
    rng = np.random.default_rng(561)
    w1 = rng.normal(0, 0.5, (6, 12)).astype(np.float32)
    b1 = rng.normal(0, 0.5, (12,)).astype(np.float32)
    w2 = rng.normal(0, 0.5, (4, 12)).astype(np.float32)
    b2 = rng.normal(0, 0.5, (4,)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node('MatMul', ['x', 'w1'], ['m']), helper.make_node('Add', ['m', 'b1'], ['h']),
         helper.make_node('Tanh', ['h'], ['t']), helper.make_node('Gemm', ['t', 'w2', 'b2'], ['y'], transB=1)],
        'selftest',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [5, 6])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [5, 4])],
        [numpy_helper.from_array(a, n) for a, n in ((w1, 'w1'), (b1, 'b1'), (w2, 'w2'), (b2, 'b2'))])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 8
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, 'model.onnx')
    onnx.save(model, model_path)
    record = reference(model_path, out_dir, seed=7, any_version=True)
    pinned = record['onnxruntime'] == ORT_VERSION
    x = load_tensor(os.path.join(out_dir, 'input_0.pb'))
    y = load_tensor(os.path.join(out_dir, 'output_0.pb'))
    exact = np.tanh(x.astype(np.float64) @ w1.astype(np.float64) + b1) @ w2.astype(np.float64).T + b2
    passes, worst = within(y, exact)
    print(f"onnxruntime {record['onnxruntime']} ({'the fixed version' if pinned else 'NOT the fixed version ' + ORT_VERSION}), "
          f"CPU, optimisations off, against numpy in 64 bits: worst {worst:.3e}: {'PASS' if passes else 'FAIL'}")
    ok = passes and y.shape == (5, 4) and record['providers'] == ['CPUExecutionProvider']
    if not compare_files([os.path.join(out_dir, 'output_0.pb')], [os.path.join(out_dir, 'output_0.pb')], MODEL_FACTOR):
        ok = False
    if run_bin:
        r = subprocess.run([run_bin, model_path, '--input', os.path.join(out_dir, 'input_0.pb'), '--expect', os.path.join(out_dir, 'output_0.pb'),
                            '--rtol', repr(MODEL_FACTOR), '--atol', repr(MODEL_FACTOR)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        text = (r.stdout + r.stderr).decode('utf-8', 'replace').strip()
        print(f"dyne-onnx-run against that reference: {'PASS' if r.returncode == 0 else 'FAIL'} ({text})")
        ok &= r.returncode == 0
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('model')
    r.add_argument('--out', required=True)
    r.add_argument('--input', action='append', default=[])
    r.add_argument('--seed', type=int, default=1)
    r.add_argument('--shape', action='append', default=[])
    r.add_argument('--int-range', action='append', default=[])
    r.add_argument('--any-version', action='store_true')
    c = sub.add_parser('compare')
    c.add_argument('--got', action='append', default=[])
    c.add_argument('--expected', action='append', default=[])
    c.add_argument('--factor', type=float, default=MODEL_FACTOR)
    s = sub.add_parser('selftest')
    s.add_argument('--out', default=os.path.join('target', 'onnx-runtime-reference-selftest'))
    s.add_argument('--run-bin')
    s.add_argument('--require-ort', action='store_true')
    a = p.parse_args()
    if a.command == 'run':
        record = reference(a.model, a.out, a.input, a.seed, dict(pairs(t, '--shape') for t in a.shape),
                           dict(pairs(t, '--int-range') for t in a.int_range), a.any_version)
        print(f"onnxruntime {record['onnxruntime']}, CPU, optimisations off: {len(record['inputs'])} inputs and "
              f"{len(record['outputs'])} outputs written to {a.out}")
    elif a.command == 'compare':
        sys.exit(0 if compare_files(a.got, a.expected, a.factor) else 1)
    else:
        sys.exit(0 if selftest(a.out, a.run_bin, a.require_ort) else 1)


if __name__ == '__main__':
    main()
