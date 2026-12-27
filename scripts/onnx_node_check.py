"""Checks Dyne's supported ONNX operators against the ONNX project's test data for single nodes (issue #561).

    python3 scripts/onnx_node_check.py --out DIR [--run-bin target/release/dyne-onnx-run] [--list]

The onnx package builds its node test cases (a model of one node, inputs, expected outputs) in memory
(onnx.backend.test.case.node). This script takes the cases whose operator Dyne supports, leaves out the
"_expanded" variants (the same node rewritten with other operators), writes each case's model and tensors to DIR
and runs dyne-onnx-run (Rust, crates/dyne-split/src/onnx_run.rs) on it with --rtol 1e-5 --atol 1e-7. Nothing is
decided here: the comparison and the refusals are dyne-onnx-run's.

Result per case: PASS (within the tolerance), FAIL (outside it), or REFUSED with the error code when the
evaluator states that it does not implement that form (another data type, a tensor of more dimensions).
The exit status is 0 if no case fails and every case in REQUIRED passes. --list prints the names by result.

The tolerance: |got - expected| <= 1e-7 + 1e-5 * |expected|. The absolute part matters only next to zero, where
the expected value itself is a 32-bit rounding of a tiny number.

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


def main():
    import numpy as np
    import onnx
    from onnx import numpy_helper

    import onnx_import

    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-bin', default=os.path.join(os.path.dirname(HERE), 'target', 'release',
                                                      'dyne-onnx-run' + ('.exe' if os.name == 'nt' else '')))
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # the package's own cases for other operators overflow on purpose
        import onnx.backend.test.case.node as node_cases
        cases = node_cases.collect_testcases(None)

    results = {}
    for c in sorted(cases, key=lambda c: c.name):
        if c.kind != 'node' or c.name.endswith('_expanded') or '_expanded_' in c.name:
            continue
        ops = {n.op_type for n in c.model.graph.node}
        if len(c.model.graph.node) != 1 or not ops <= onnx_import.SUPPORTED_OPS:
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
            cmd = [a.run_bin, model_path, '--rtol', '1e-5', '--atol', '1e-7']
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
    for n in missing:
        print(f'required case {n}: {results.get(n, "not in this version of the onnx package")}')
    print(f'onnx {onnx.__version__}: {len(results)} node cases of supported operators: {len(passed)} pass, '
          f'{len(refused)} refused with a stated reason, {len(failed)} fail; '
          f'{len(REQUIRED) - len(missing)} of {len(REQUIRED)} required cases pass')
    sys.exit(0 if not failed and not missing else 1)


if __name__ == '__main__':
    main()
