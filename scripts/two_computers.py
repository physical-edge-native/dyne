#!/usr/bin/env python3
"""Heat and a dense ONNX model on two computers, compared with one (issue #625).

On the other computer, with its own address in your network:
  dyne node --listen 192.168.1.20:4700        (prints an address and a key)
Then here:
  python scripts/two_computers.py 192.168.1.20:4700 KEY
  python scripts/two_computers.py 192.168.1.20:4700 KEY --engine cuda     this computer's parts on its GPU as well
  python scripts/two_computers.py --practice                              without another computer: a node in this one

What it does: splits each input over two devices, `here` and `there`, runs it with `dyne run --on`, and runs the same input
on one device here. The two results must have the same SHA-256. With --engine the parts here are computed by another runtime
(or the CUDA kernel), and the result must agree within the tolerance that the run states. The times are measured, and the
table is kept in target/two-computers/results.md (results-cuda.md with --engine cuda). It writes only below target/two-computers.

The devices' speeds in the map are not those of your computers: they are there so that both get work. So the run's line
about the estimate says nothing here.

Needs the release build (cargo build --release -p dyne-split; for --engine also cargo build --release -p dyne-gpu --features
onnxruntime,cuda, and once scripts/gpu_check.py with and without --physics, which installs what the GPU needs). Standard
library only. Written by an AI assistant (Claude Code), 2027-01-01.
"""
import argparse
import array
import os
import random
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'target', 'two-computers')
EXE = '.exe' if os.name == 'nt' else ''


def varint(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out + bytes([n]))


def number(field, n):
    return varint(field << 3) + varint(n)


def block(field, content):
    content = content.encode() if isinstance(content, str) else content
    return varint(field << 3 | 2) + varint(len(content)) + content


def dense(path, width, layers):
    """An ONNX file: x (1 x width), then `layers` times MatMul, Relu and a sum with the layer's input; 32 bits."""
    draw = random.Random(1)
    graph, constants, cur = b'', b'', 'x'
    for k in range(layers):
        for op, reads, out in [('MatMul', [cur, f'w{k}'], f'm{k}'), ('Relu', [f'm{k}'], f'r{k}'), ('Add', [cur, f'r{k}'], f'a{k}')]:
            graph += block(1, b''.join(block(1, r) for r in reads) + block(2, out) + block(3, f'{op}_{out}') + block(4, op))
        weights = array.array('f', (draw.uniform(-1, 1) / width ** 0.5 for _ in range(width * width)))
        if sys.byteorder != 'little':
            weights.byteswap()
        constants += block(5, number(1, width) + number(1, width) + number(2, 1) + block(8, f'w{k}') + block(9, weights.tobytes()))
        cur = f'a{k}'

    def value(name):
        shape = b''.join(block(1, number(1, n)) for n in (1, width))
        return block(1, name) + block(2, block(1, number(1, 1) + block(2, shape)))
    graph += block(2, 'dense') + constants + block(11, value('x')) + block(12, value(cur))
    with open(path, 'wb') as f:
        f.write(number(1, 8) + block(7, graph) + block(8, block(1, '') + number(2, 17)))


def heat(path, side, steps):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'[problem]\nkind = "heat"\ngrid = [{side}, {side}, {side}]\nspacing = 1\ndt = 1\nsteps = {steps}\n\n[coefficients]\nalpha = 0.15\n')


def devices(path, names, gpu, memory):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'networks:\n  - {{id: lan, kind: wired, devices: [{", ".join(names)}]}}\ndevices:\n')
        for n in names:
            f.write(f'  - {{id: {n}, class: {"gpu" if gpu and n == "here" else "cpu"}, flops: 1000000, storage_bytes_per_s: 1000000000, memory_bytes: {memory}}}\n')


def found(pattern, text):
    m = re.search(pattern, text)
    if not m:
        sys.exit(f'FAIL: the run does not say {pattern!r}:\n{text}')
    return m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('address', nargs='?', help='what `dyne node` printed: ip:port')
    ap.add_argument('key', nargs='?')
    ap.add_argument('--practice', action='store_true', help='start the other node in this computer')
    ap.add_argument('--engine', help='auto, cuda or cpu: for the parts here')
    ap.add_argument('--small', action='store_true', help='small inputs, to try the route')
    ap.add_argument('--bin', default=os.path.join(ROOT, 'target', 'release'), help='the folder of the programs')
    a = ap.parse_args()
    if a.practice == bool(a.address) or bool(a.address) != bool(a.key):
        ap.error('give the address and the key that `dyne node` printed, or --practice')
    a.bin = os.path.abspath(a.bin)
    program = os.path.join(a.bin, 'dyne' + EXE)
    runner = os.path.join(a.bin, 'dyne-gpu' + EXE) if a.engine else program
    for p in {program, runner}:
        if not os.path.exists(p):
            sys.exit(f'{p} is missing: see --help for how to build it')
    inputs = os.path.join(WORK, 'inputs')
    results = os.path.join(WORK, f'results{"-practice" if a.practice else ""}{"-" + a.engine if a.engine else ""}.md')
    shutil.rmtree(inputs, ignore_errors=True)
    os.makedirs(inputs)
    os.chdir(inputs)

    def dyne(which, *args, kind=None):
        env = dict(os.environ)
        if a.engine and kind and 'DYNE_PYTHON' not in env:
            venv = os.path.join(ROOT, 'target', 'gpu-check', 'venv-physics' if kind == 'heat' else 'venv-' + ('cuda' if a.engine == 'auto' else a.engine))
            env['DYNE_PYTHON'] = os.path.join(venv, *(['Scripts', 'python.exe'] if os.name == 'nt' else ['bin', 'python']))
        r = subprocess.run([which, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8', errors='replace', env=env)
        if r.returncode != 0:
            sys.exit(f'FAIL: dyne {" ".join(args)}\n{r.stdout}{r.stderr}')
        return r.stdout + r.stderr

    node = None
    if a.practice:
        node = subprocess.Popen([program, 'node', '--listen', '127.0.0.1:0'], stdout=subprocess.PIPE, encoding='utf-8')
        a.address, a.key = (node.stdout.readline().split()[-1] for _ in range(2))
    try:
        with open('computers.txt', 'w', encoding='utf-8') as f:
            f.write(f'here here\nthere {a.address} {a.key}\n')
        side, steps, width = (24, 20, 128) if a.small else (128, 200, 1024)
        heat('heat.toml', side, steps)
        dense('dense.onnx', width, 8)
        whole, grid, weights = 1 << 34, side ** 3 * 16, 8 * width * width * 4
        cases = [('heat', 'heat.toml', 2, whole), ('heat in turns', 'heat.toml', 8, grid // 2), ('dense', 'dense.onnx', 2, whole), ('dense in turns', 'dense.onnx', 4, weights * 6 // 10 + (1 << 20))]
        rows, bad = [], 0
        for name, file, parts, memory in cases:
            kind = name.split()[0]
            same_format = ['--set', 'compute_format=f32'] if kind == 'heat' else []
            devices('two.yaml', ['here', 'there'], a.engine, memory)
            devices('one.yaml', ['here'], False, whole)
            for d in ('one', 'two'):
                shutil.rmtree(d, ignore_errors=True)
            plan = dyne(program, 'partition', file, '--devices', 'two.yaml', '--parts', str(parts), *same_format, '-o', 'two')
            if ': 2 devices' not in plan.splitlines()[0]:
                sys.exit(f'FAIL: the plan does not use both devices:\n{plan}')
            dyne(program, 'partition', file, '--devices', 'one.yaml', '--parts', '1', *same_format, '-o', 'one')
            alone = dyne(program, 'run', 'one')
            engine = ['--engine', a.engine, '--verify-single'] if a.engine else []
            both = dyne(runner, 'run', 'two', '--on', 'computers.txt', *engine, kind=kind)
            if a.engine:
                good, what = 'compared with one device: within the tolerance' in both or 'bit for bit: yes' in both, 'within the tolerance'
            else:
                sha = r'sha256 of the final values (\w+)'
                good, what = found(sha, alone) == found(sha, both), 'the same bits'
            bad += not good
            sent = int(found(r'sent between the computers: (\d+) values', both))
            row = (name, plan.splitlines()[0].split(': ', 1)[1], what if good else 'DIFFERENT', found(r'measured time: ([^(]+) \(', alone), found(r'measured time: ([^(]+) \(', both), found(r'ready, after (.+)', both), f'{sent * 8 / 1e6:.2f} MB', found(r'(\d+) connections were made again', both))
            rows.append(row)
            print(f'{name}: {row[2]}; one computer {row[3]}, two computers {row[4]}, files sent and checked in {row[5]}, {row[6]} exchanged, {row[7]} connections made again', flush=True)
        head = ('case', 'split', 'result', 'one computer', 'two computers', 'files sent and checked', 'values exchanged', 'connections made again')
        with open(results, 'w', encoding='utf-8') as f:
            f.write(f'Two computers{" (practice: both in one computer)" if a.practice else ""}{", engine " + a.engine if a.engine else ""}\n\n')
            for r in (head, ['---'] * len(head), *rows):
                f.write('| ' + ' | '.join(r) + ' |\n')
    finally:
        if node:
            node.kill()
            node.wait()
    print(f'{len(cases) - bad} of {len(cases)} cases PASS{". This was practice: both nodes were in this computer" if a.practice else ""}; the table is in {results}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
