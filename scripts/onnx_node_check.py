"""Checks Dyne's supported ONNX operators against the ONNX project's test data for single nodes (issue #561).

    python3 scripts/onnx_node_check.py --out DIR [--run-bin target/release/dyne-onnx-run] [--list]

The onnx package builds its node test cases (a model of one node, inputs, expected outputs) in memory
(onnx.backend.test.case.node). This script takes the cases whose operator Dyne supports (the list printed by
dyne-onnx-ops --supported, the table in crates/dyne-split/src/onnx_ops.rs, which is longer than the list of
operators that scripts/onnx_import.py converts to a dense network), leaves out the
"_expanded" variants (the same node rewritten with other operators), writes each case's model and tensors to DIR
and runs dyne-onnx-run (Rust, crates/dyne-split/src/onnx_run.rs) on it with --rtol 1e-5 --atol 1e-5. Nothing is
decided here: the comparison and the refusals are dyne-onnx-run's.

Result per case: PASS (within the tolerance), FAIL (outside it), or REFUSED with the error code when the
evaluator states that it does not implement that form (another data type, a tensor of more dimensions).
The exit status is 0 if no case fails and every case in REQUIRED passes. --list prints the names by result.

The tolerance: |got - expected| <= 1e-5 * (1 + |expected|), the measure of the requirement itself. The absolute
part matters next to zero: the expected values are 32-bit results of sums of many terms, so an element that
should be about zero carries an error of about 1e-7 of the terms' size, far more than 1e-5 of its own size.

The cases in WITNESS are compared with ONNX Runtime's result for the same model and inputs instead of the
package's expected values, each for the reason written next to its name. Without onnxruntime such a case is
reported as skipped (--require-ort makes that a failure).

With the onnxruntime package installed it also compares dyne-onnx-run with ONNX Runtime: two dense networks
(Gemm and Tanh, 32-bit and 64-bit weights, from scripts/onnx_check.py's helper) on a batch of 100 random inputs
each, with |got - expected| <= 1e-5 * (1 + |expected|). The absolute part is larger here on purpose: ONNX Runtime
computes a 32-bit network in 32-bit arithmetic, so each of its outputs carries an error of about 1e-7 of the
largest intermediate value (about 1 in these networks), whatever the size of the output itself; an output near
zero then differs by more than 1e-5 of its own size from the exactly rounded result (measured: 1.1e-4 at an output
of 1e-3). scripts/onnx_check.py uses the same kind of measure, max|difference| / max(1, max|expected|). Without onnxruntime that part is reported as skipped (--require-ort makes it fail).

Needs numpy and onnx. Written by an AI assistant (Claude Code), 2026-12-27.
"""
import argparse
import json
import os
import subprocess
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# the plain 32-bit forms of the operators of a dense network: these must pass, not only "not fail"
REQUIRED = [
    'test_add', 'test_add_bcast', 'test_gemm_all_attributes', 'test_gemm_alpha', 'test_gemm_beta',
    'test_gemm_default_matrix_bias', 'test_gemm_default_no_bias', 'test_gemm_default_scalar_bias',
    'test_gemm_default_single_elem_vector_bias', 'test_gemm_default_vector_bias', 'test_gemm_default_zero_bias',
    'test_gemm_transposeA', 'test_gemm_transposeB', 'test_matmul_2d', 'test_relu', 'test_sigmoid',
    'test_sigmoid_example', 'test_tanh', 'test_tanh_example',
]


# cases whose expected values in the onnx package cannot be met to 1e-5 by any exact computation
WITNESS = {
    # the package writes this case's expected values with 4 decimals; ONNX Runtime is 2.9e-4 away from them too
    'test_averagepool_2d_ceil_last_window_starts_on_pad': 'the expected values are written to 4 decimals',
}


def one_thread(ort):
    """With several threads ONNX Runtime 1.29.0 loses terms of a ScatterND with a reduction."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return options


def onnxruntime_outputs(model_path, model, inputs):
    """ONNX Runtime's outputs for a case, or None if onnxruntime is not installed."""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    names = [i.name for i in model.graph.input]
    session = ort.InferenceSession(model_path, one_thread(ort), providers=['CPUExecutionProvider'])
    return session.run(None, dict(zip(names, inputs)))


def main():
    import numpy as np
    import onnx
    from onnx import numpy_helper

    import onnx_import

    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-bin', default=os.path.join(os.path.dirname(HERE), 'target', 'release',
                                                      'dyne-onnx-run' + ('.exe' if os.name == 'nt' else '')))
    ap.add_argument('--ops-bin', default=None, help='dyne-onnx-ops; default: next to --run-bin')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--require-ort', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ops_bin = a.ops_bin or os.path.join(os.path.dirname(a.run_bin), 'dyne-onnx-ops' + ('.exe' if os.name == 'nt' else ''))
    listed = subprocess.run([ops_bin, '--supported'], stdout=subprocess.PIPE, check=True).stdout.decode('utf-8')
    supported = {line.strip() for line in listed.splitlines() if line.strip()}
    # the importer converts a part of them; it may not name an operator the table does not hold
    unknown = sorted(onnx_import.SUPPORTED_OPS - supported)
    if unknown:
        print('scripts/onnx_import.py names operators that dyne-onnx-ops --supported does not: ' + ', '.join(unknown))
        sys.exit(1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # the package's own cases for other operators overflow on purpose
        import onnx.backend.test.case.node as node_cases
        cases = node_cases.collect_testcases(None)

    results = {}
    for c in sorted(cases, key=lambda c: c.name):
        if c.kind != 'node' or c.name.endswith('_expanded') or '_expanded_' in c.name:
            continue
        ops = {n.op_type for n in c.model.graph.node}
        if len(c.model.graph.node) != 1 or not ops <= supported:
            continue
        d = os.path.join(a.out, c.name)
        os.makedirs(d, exist_ok=True)
        model_path = os.path.join(d, 'model.onnx')
        onnx.save(c.model, model_path)
        verdicts = []
        for k, (inputs, outputs) in enumerate(c.data_sets):
            inputs = [np.asarray(x) if isinstance(x, np.generic) else x for x in inputs]
            outputs = [np.asarray(x) if isinstance(x, np.generic) else x for x in outputs]
            if not all(isinstance(x, np.ndarray) for x in inputs + outputs):
                verdicts.append('REFUSED (an input or output is a list or an optional value, not a tensor)')
                continue
            if c.name in WITNESS:
                outputs = onnxruntime_outputs(model_path, c.model, inputs)
                if outputs is None:
                    verdicts.append('FAIL (needs onnxruntime: ' + WITNESS[c.name] + ')' if a.require_ort
                                    else 'REFUSED (skipped without onnxruntime: ' + WITNESS[c.name] + ')')
                    continue
            cmd = [a.run_bin, model_path, '--rtol', '1e-5', '--atol', '1e-5']
            for kind, arrays in (('input', inputs), ('expect', outputs)):
                for i, arr in enumerate(arrays):
                    p = os.path.join(d, f'{kind}_{k}_{i}.pb')
                    with open(p, 'wb') as f:
                        f.write(numpy_helper.from_array(arr).SerializeToString())
                    cmd += ['--' + kind, p]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode == 0:
                verdicts.append('PASS')
            elif r.stderr.strip():
                try:
                    verdicts.append('REFUSED ' + json.loads(r.stderr.decode('utf-8').splitlines()[0])['code'])
                except (ValueError, KeyError, IndexError):
                    verdicts.append('FAIL (no structured error): ' + r.stderr.decode('utf-8', 'replace').strip())
            else:
                verdicts.append('FAIL ' + r.stdout.decode('utf-8', 'replace').strip())
        results[c.name] = verdicts[0] if len(set(verdicts)) == 1 else 'FAIL (data sets differ): ' + '; '.join(verdicts)

    passed = sorted(n for n, v in results.items() if v == 'PASS')
    refused = sorted(n for n, v in results.items() if v.startswith('REFUSED'))
    failed = sorted(n for n, v in results.items() if v.startswith('FAIL'))
    missing = [n for n in REQUIRED if results.get(n) != 'PASS']
    if a.list:
        for n in passed:
            print(f'PASS {n}')
        for n in refused:
            print(f'{results[n]} {n}')
    for n in failed:
        print(f'{n}: {results[n]}')
    for n in sorted(WITNESS):
        if n in results:
            print(f'{n}: compared with ONNX Runtime, not with the package ({WITNESS[n]}): {results[n]}')
    for n in missing:
        print(f'required case {n}: {results.get(n, "not in this version of the onnx package")}')
    by_op = {}
    for c in cases:
        if c.name in results:
            tally = by_op.setdefault(c.model.graph.node[0].op_type, [0, 0, 0])
            tally[0 if results[c.name] == 'PASS' else 1 if results[c.name].startswith('REFUSED') else 2] += 1
    if a.list:
        for op in sorted(supported):
            p, r, f = by_op.get(op, [0, 0, 0])
            print(f'operator {op}: {p} pass, {r} refused, {f} fail' if p + r + f else f'operator {op}: no node case')
    print(f'onnx {onnx.__version__}: {len(results)} node cases of supported operators: {len(passed)} pass, '
          f'{len(refused)} refused with a stated reason, {len(failed)} fail; '
          f'{len(REQUIRED) - len(missing)} of {len(REQUIRED)} required cases pass')
    ort_ok = compare_with_onnxruntime(a, np, onnx, numpy_helper)
    sys.exit(0 if not failed and not missing and ort_ok else 1)


def compare_with_onnxruntime(a, np, onnx, numpy_helper):
    """dyne-onnx-run against ONNX Runtime on two dense networks, 100 inputs each. True if both are within the
    tolerance, or if onnxruntime is missing and not required."""
    try:
        import onnxruntime as ort
    except ImportError:
        print('onnxruntime comparison: ' + ('FAIL (onnxruntime is not installed)' if a.require_ort else 'skipped (onnxruntime is not installed)'))
        return not a.require_ort
    from onnx import TensorProto

    import onnx_check

    ok = True
    for label, np_dtype, tp_dtype in (('f32', np.float32, TensorProto.FLOAT), ('f64', np.float64, TensorProto.DOUBLE)):
        rng = np.random.default_rng(561)
        model = onnx_check.model_gemm_tanh(rng, [8, 16, 16, 3], np_dtype, tp_dtype)
        x = rng.normal(0, 1, (100, 8)).astype(np_dtype)
        d = os.path.join(a.out, 'ort_' + label)
        os.makedirs(d, exist_ok=True)
        model_path = os.path.join(d, 'model.onnx')
        onnx.save(model, model_path)
        y = ort.InferenceSession(model_path, one_thread(ort), providers=['CPUExecutionProvider']).run(None, {'x': x})[0]
        for name, arr in (('input', x), ('expect', y)):
            with open(os.path.join(d, name + '.pb'), 'wb') as f:
                f.write(numpy_helper.from_array(arr).SerializeToString())
        r = subprocess.run([a.run_bin, model_path, '--input', os.path.join(d, 'input.pb'),
                            '--expect', os.path.join(d, 'expect.pb'), '--rtol', '1e-5', '--atol', '1e-5'],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        text = (r.stdout + r.stderr).decode('utf-8', 'replace').strip()
        print(f"onnxruntime {ort.__version__} comparison, {label}, 100 inputs: {'PASS' if r.returncode == 0 else 'FAIL'} ({text})")
        ok &= r.returncode == 0
    return ok


if __name__ == '__main__':
    main()
