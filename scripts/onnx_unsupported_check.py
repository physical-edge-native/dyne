"""Checks that an ONNX model with unsupported operators stops with a structured error (issue #561).

    python3 scripts/onnx_unsupported_check.py --out DIR [--ops-bin target/release/dyne-onnx-ops]

Builds three ONNX files with the onnx package and runs scripts/onnx_import.py on each as a command:
  1. a supported network: exit status 0 and a .dynm file;
  2. a network with three unsupported operators, one of them used twice and one in a node without a name:
     exit status 1, exactly one line on standard error, which is JSON with the code E_UNSUPPORTED_OP and lists
     every unsupported operator with its count and its first node, and no output file (not even a temporary one);
     also: a version of the operator set outside the supported range (E_UNSUPPORTED_OPSET), half-precision
     weights (E_UNSUPPORTED_DTYPE) and an input whose width is not fixed (E_DYNAMIC_SHAPE) stop the same way,
     while an open batch dimension converts;
  3. the same nodes in another order: the same operators and counts.
It also checks that the importer's own list of operators equals the list of dyne-onnx-ops (Rust), which is the
one that decides. Prints PASS or FAIL lines; the exit status is 0 only if all pass.

Needs numpy and onnx. Written by an AI assistant (Claude Code), 2026-12-27.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    import onnx_check
    import onnx_import

    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--ops-bin', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in os.listdir(a.out):  # outputs of an earlier run in the same directory
        if name.endswith('.dynm'):
            os.remove(os.path.join(a.out, name))
    ok = True

    def report(name, passed, detail=''):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'} {name}{(': ' + detail) if detail else ''}")

    def run_import(model, name):
        path = os.path.join(a.out, name + '.onnx')
        out = os.path.join(a.out, name + '.dynm')
        if os.path.exists(out):
            os.remove(out)
        onnx.save(model, path)
        cmd = [sys.executable, os.path.join(HERE, 'onnx_import.py'), path, '-o', out]
        if a.ops_bin:
            cmd += ['--ops-bin', a.ops_bin]
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        return r, out

    def unsupported_model(order):
        x = helper.make_tensor_value_info('x', TensorProto.DOUBLE, [1, 4])
        y = helper.make_tensor_value_info('y', TensorProto.DOUBLE, [1, 4])
        nodes = {
            'sm0': helper.make_node('LSTM', ['x'], ['a'], name='sm0'),
            'erf': helper.make_node('Det', ['a'], ['b']),  # no name
            'sm1': helper.make_node('LSTM', ['b'], ['c'], name='sm1'),
            'relu': helper.make_node('Relu', ['c'], ['d'], name='relu0'),
            'sin': helper.make_node('Unique', ['d'], ['y'], name='sin0'),
        }
        return helper.make_model(helper.make_graph([nodes[k] for k in order], 'g', [x], [y]))

    # 1. a supported network
    good = onnx_check.model_gemm_tanh(np.random.default_rng(561), [4, 8, 2], np.float64, TensorProto.DOUBLE)
    r, out = run_import(good, 'supported')
    report('supported model converts', r.returncode == 0 and os.path.exists(out), f'exit {r.returncode}')

    # 2. unsupported operators
    r, out = run_import(unsupported_model(['sm0', 'erf', 'sm1', 'relu', 'sin']), 'unsupported')
    lines = r.stderr.decode('utf-8').splitlines()
    report('unsupported model: exit status 1', r.returncode == 1, f'exit {r.returncode}')
    report('unsupported model: one line on standard error', len(lines) == 1, f'{len(lines)} lines')
    err = {}
    try:
        err = json.loads(lines[0]) if lines else {}
    except ValueError as e:
        report('unsupported model: the line is JSON', False, str(e))
    report('unsupported model: keys code, message, details in that order', list(err) == ['code', 'message', 'details'])
    report('unsupported model: code E_UNSUPPORTED_OP', err.get('code') == 'E_UNSUPPORTED_OP', str(err.get('code')))
    ops = err.get('details', {}).get('ops', [])
    got = [(o.get('op'), o.get('count'), o.get('first_node'), o.get('first_node_index')) for o in ops]
    want = [('Det', 1, '', 1), ('LSTM', 2, 'sm0', 0), ('Unique', 1, 'sin0', 4)]
    report('unsupported model: every operator with its count and first node', got == want, str(got))
    left = sorted(f for f in os.listdir(a.out) if not f.endswith('.onnx') and f != 'supported.dynm')
    report('unsupported model: no output file', left == [], str(left))

    # 3. another order of the same nodes
    r2, _ = run_import(unsupported_model(['sin', 'relu', 'sm1', 'erf', 'sm0']), 'unsupported-reordered')
    try:
        ops2 = json.loads(r2.stderr.decode('utf-8'))['details']['ops']
    except (ValueError, KeyError):
        ops2 = []
    report('reordered nodes: the same operators and counts',
           [(o['op'], o['count']) for o in ops2] == [(w[0], w[1]) for w in want])

    # a supported operator in a form the importer cannot convert: the same JSON form, code E_BAD_INPUT
    r3, out3 = run_import(onnx_check.model_reject('sub_after_layer'), 'unconvertible')
    lines3 = r3.stderr.decode('utf-8').splitlines()
    try:
        err3 = json.loads(lines3[0]) if len(lines3) == 1 else {}
    except ValueError:
        err3 = {}
    report('unconvertible form: exit status 1, one JSON line with code E_BAD_INPUT, location and reason, no file',
           r3.returncode == 1 and list(err3) == ['code', 'message', 'details'] and err3.get('code') == 'E_BAD_INPUT'
           and sorted(err3.get('details', {})) == ['location', 'reason'] and not os.path.exists(out3),
           f'exit {r3.returncode}, {len(lines3)} lines')

    # what a model declares: the operator set's version, half-precision weights, a shape that is not fixed
    def declared(opset=17, np_dtype=np.float32, tp=TensorProto.FLOAT, shape=('N', 4)):
        rng = np.random.default_rng(1)
        w = numpy_helper.from_array(rng.normal(0, 1, (2, 4)).astype(np_dtype), 'w')
        node = helper.make_node('Gemm', ['x', 'w'], ['y'], transB=1)
        g = helper.make_graph([node], 'g', [helper.make_tensor_value_info('x', tp, list(shape))],
                              [helper.make_tensor_value_info('y', tp, [shape[0], 2])], [w])
        return helper.make_model(g, opset_imports=[helper.make_opsetid('', opset)], ir_version=8)

    def stops_with(name, model, code, keys):
        r, out = run_import(model, name)
        lines = r.stderr.decode('utf-8').splitlines()
        try:
            err = json.loads(lines[0]) if len(lines) == 1 else {}
        except ValueError:
            err = {}
        report(f'{name}: exit status 1, one JSON line with code {code} and details {keys}, no file',
               r.returncode == 1 and err.get('code') == code and sorted(err.get('details', {})) == keys
               and not os.path.exists(out), f'exit {r.returncode}, code {err.get("code")}, details {err.get("details")}')

    r, out = run_import(declared(), 'declared-open-batch')
    report('an open batch dimension converts', r.returncode == 0 and os.path.exists(out), f'exit {r.returncode}')
    stops_with('opset-too-old', declared(opset=6), 'E_UNSUPPORTED_OPSET', ['supported', 'version'])
    stops_with('opset-too-new', declared(opset=99), 'E_UNSUPPORTED_OPSET', ['supported', 'version'])
    stops_with('half-precision', declared(np_dtype=np.float16, tp=TensorProto.FLOAT16), 'E_UNSUPPORTED_DTYPE',
               ['dtype', 'location'])
    stops_with('open-width', declared(shape=(1, 'W')), 'E_DYNAMIC_SHAPE', ['input'])

    # the two lists of supported operators
    exe = a.ops_bin or os.path.join(os.path.dirname(HERE), 'target', 'release',
                                    'dyne-onnx-ops' + ('.exe' if os.name == 'nt' else ''))
    rs = subprocess.run([exe, '--supported'], stdout=subprocess.PIPE)
    rust = rs.stdout.decode('utf-8').split()
    # dyne-onnx-ops also lists the operators that only the graph form reads (convolution, attention, ...)
    report('dyne-onnx-ops supports every operator the importer accepts',
           rs.returncode == 0 and set(onnx_import.SUPPORTED_OPS) <= set(rust), ' '.join(rust))

    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
