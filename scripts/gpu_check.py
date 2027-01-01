#!/usr/bin/env python3
"""Computes small models on this PC's GPU and compares them with the CPU, in one command (issue #569).

  python scripts/gpu_check.py                      an NVIDIA GPU (CUDA), on Windows or Linux
  python scripts/gpu_check.py --provider directml  any GPU with DirectX 12, on Windows (32 bits only)

What it does:
  1. makes a Python environment of its own in target/gpu-check/venv-<provider> and installs numpy and ONNX Runtime with
     the CUDA libraries into it. The download is between 1 and 2 GB for CUDA; nothing else on the PC is changed, and no
     CUDA toolkit is needed, only the graphics driver (r580 or newer);
  2. builds dyne-gpu-check (crates/dyne-gpu) with cargo;
  3. runs it: the device used, the times, the largest difference from the CPU. The table is kept in
     target/gpu-check/results.md and results.json.
A second run finds the environment and only does steps 2 and 3. To undo everything, delete target/gpu-check.

Needs Python 3.11 to 3.14 and Rust (cargo). --python PYTHON uses an interpreter that has the packages already and
installs nothing; --dry-run prints the commands. Other options go to dyne-gpu-check (--small, --repeat N).
Standard library only. Written by an AI assistant (Claude Code), 2027-01-01.
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'target', 'gpu-check')
ORT = '1.29.0'  # crates/dyne-gpu/src/ort.rs: ORT_VERSION
PACKAGES = {
    'cuda': ['numpy', f'onnxruntime-gpu[cuda,cudnn]=={ORT}'],
    'directml': ['numpy', 'onnxruntime-directml'],
    'cpu': ['numpy', f'onnxruntime=={ORT}'],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--provider', choices=sorted(PACKAGES), default='cuda')
    ap.add_argument('--python', help='an interpreter that has numpy and onnxruntime')
    ap.add_argument('--dry-run', action='store_true')
    a, rest = ap.parse_known_args()

    def call(command, env=None):
        print('>', subprocess.list2cmdline(command), flush=True)
        if not a.dry_run:
            subprocess.run(command, cwd=ROOT, env=env, check=True)

    if not a.dry_run and not shutil.which('cargo'):
        sys.exit('cargo was not found: install Rust from https://rustup.rs')
    python = a.python
    if python is None:
        if not (3, 11) <= sys.version_info[:2] <= (3, 14):
            sys.exit(f'ONNX Runtime {ORT} has packages for Python 3.11 to 3.14; this is {sys.version.split()[0]}')
        if a.provider == 'directml' and os.name != 'nt':
            sys.exit('DirectML is for Windows')
        venv = os.path.join(WORK, f'venv-{a.provider}')
        python = os.path.join(venv, 'Scripts', 'python.exe') if os.name == 'nt' else os.path.join(venv, 'bin', 'python')
        done = os.path.join(venv, 'dyne-installed')
        if not os.path.exists(done):
            call([sys.executable, '-m', 'venv', venv])
            call([python, '-m', 'pip', 'install', *PACKAGES[a.provider]])
            if not a.dry_run:
                open(done, 'w').close()
    env = dict(os.environ, DYNE_PYTHON=python)
    if a.provider == 'directml':
        env['DYNE_ANY_ORT'] = '1'  # its package is never the version the other two have
    try:
        call(['cargo', 'run', '--release', '-p', 'dyne-gpu', '--features', 'onnxruntime', '--bin', 'dyne-gpu-check', '--', '--provider', a.provider, '--out', WORK, *rest], env)
    except subprocess.CalledProcessError as e:
        sys.exit(f'FAIL (exit status {e.returncode}); the message above says why')
    if not a.dry_run:
        print(f'kept in {os.path.join(WORK, "results.md")}')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f'FAIL: {subprocess.list2cmdline(e.cmd)} (exit status {e.returncode})')
