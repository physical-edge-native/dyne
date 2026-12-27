"""From an ONNX network to a split run, in one command (issue #531, goal G5 of #205).

    python3 scripts/dyne_split_onnx.py model.onnx --devices N [--split rows|layers|greedy|multilevel|all]
                                       [--device-kib 16] [--input-seed 1] [--dtype auto|f64|f32]
                                       [--bin target/release/dyne-split-run]

Converts the ONNX file with scripts/onnx_import.py (dense layers and the activations it lists) into a temporary
.dynm file, then runs dyne-split-run on it: the network is split over N devices, each split is run on the PC with one
thread per device and checked bit for bit against mlp-core's unsplit inference. The exit status is dyne-split-run's
(1 if any split is not bit-exact). An ONNX file that cannot be converted gives one line of JSON with the code
E_BAD_INPUT on standard error and exit status 1. A model with unsupported operators
stops first: dyne-onnx-ops (Rust, issue #561) writes one line of JSON with the code E_UNSUPPORTED_OP on standard
error, listing every unsupported operator, and the exit status is 1.

Builds dyne-split-run first if --bin is missing (cargo build --release -p dyne-split --bin dyne-split-run).
Needs numpy and onnx (pip install numpy onnx).

Written by an AI assistant (Claude Code), 2026-12-26.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description='ONNX network -> split run on the PC, checked bit for bit')
    ap.add_argument('onnx')
    ap.add_argument('--devices', type=int, required=True)
    ap.add_argument('--split', default='all', choices=['rows', 'layers', 'greedy', 'multilevel', 'all'])
    ap.add_argument('--device-kib', type=int, default=16)
    ap.add_argument('--input-seed', type=int, default=1)
    ap.add_argument('--dtype', default='auto', choices=['auto', 'f64', 'f32'])
    ap.add_argument('--bin', default=os.path.join('target', 'release', 'dyne-split-run' + ('.exe' if os.name == 'nt' else '')))
    a = ap.parse_args()
    import onnx_import
    try:
        r = onnx_import.rust_op_check(a.onnx)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f'dyne_split_onnx: cannot run dyne-onnx-ops: {e}', file=sys.stderr)
        sys.exit(2)
    if r.returncode != 0:
        sys.stderr.buffer.write(r.stderr)
        sys.stderr.flush()
        sys.exit(r.returncode)
    try:
        data, n_in, layers, n_params, f32w = onnx_import.convert(a.onnx, a.dtype)
    except Exception as e:  # a form that cannot be converted, or a missing onnx package
        err = {'code': 'E_BAD_INPUT', 'message': f'bad input at {a.onnx}: {e}',
               'details': {'location': a.onnx, 'reason': str(e)}}
        sys.stderr.buffer.write((json.dumps(err, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8'))
        sys.stderr.flush()
        sys.exit(1)
    for m in onnx_import.check_limits(n_in, layers, n_params):
        print('note: ' + m)
    if not os.path.exists(a.bin):
        subprocess.run(['cargo', 'build', '--release', '-q', '-p', 'dyne-split', '--bin', 'dyne-split-run'], check=True)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, os.path.splitext(os.path.basename(a.onnx))[0] + '.dynm')
        with open(path, 'wb') as f:
            f.write(data)
        print(f'converted {a.onnx}: {n_in} inputs, {len(layers)} layers, {n_params} parameters, '
              f'{"f32" if f32w else "f64"} weights')
        r = subprocess.run([a.bin, '--dynm', path, '--devices', str(a.devices), '--split', a.split,
                            '--device-kib', str(a.device_kib), '--input-seed', str(a.input_seed)])
    sys.exit(r.returncode)


if __name__ == '__main__':
    main()
