#!/usr/bin/env python3
"""Runs in turns, measured: estimated against measured time, loading against computing, and peak memory (issue #571).

    python scripts/parts_in_turns.py [--dyne target/release/dyne] [--folder FOLDER] [--runs 5] [--devices 1|2|3]

Makes ONNX models with drawn weights (needs the packages numpy and onnx) and physics problems, measures this computer with
`dyne measure`, lets `dyne partition --parts auto` cut each for a device with a quarter of the memory that the weights, or
the grid's state, take, runs it and prints a Markdown table. Every run begins with the files out of the system's memory if the script may do that (Linux, as root); the table
says whether it did. The times are of the computer it runs on.

Written by an AI assistant (Claude Code), 2027-01-01.
"""
import argparse
import json
import pathlib
import re
import resource
import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def peak_of(process):
    """The peak memory of a running process, in a list that is filled as it runs (Linux; else it stays 0).

    The figure the system gives at the end counts the memory of this script too, which the process had before it began.
    """
    peak = [0]

    def watch():
        try:
            while True:
                found = re.search(r"VmHWM:\s+(\d+)", pathlib.Path(f"/proc/{process.pid}/status").read_text())
                if not found:
                    return
                peak[0] = max(peak[0], int(found.group(1)) * 1024)
                time.sleep(0.002)
        except OSError:
            return

    threading.Thread(target=watch, daemon=True).start()
    return peak


class Model:
    def __init__(self, shape):
        self.rng, self.nodes, self.stored, self.shape = np.random.default_rng(1), [], [], shape

    def store(self, name, values):
        self.stored.append(numpy_helper.from_array(np.asarray(values), name))
        return name

    def weight(self, name, *dims, scale=None):
        scale = scale or 1 / np.sqrt(dims[0])
        return self.store(name, self.rng.standard_normal(dims, dtype=np.float32) * np.float32(scale))

    def node(self, op, inputs, output, **attributes):
        self.nodes.append(helper.make_node(op, inputs, [output], **attributes))
        return output

    def save(self, path, output):
        graph = helper.make_graph(self.nodes, path.stem, [helper.make_tensor_value_info("x", TensorProto.FLOAT, self.shape)],
                                  [helper.make_tensor_value_info(output, TensorProto.FLOAT, None)], self.stored)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.save(model, str(path), save_as_external_data=True, location=path.name + ".data", size_threshold=1024)


def transformer(path, layers, dim, tokens, heads):
    m, x, each = Model([1, tokens, dim]), "x", dim // heads
    m.store("split", np.array([1, tokens, heads, each]))
    m.store("join", np.array([1, tokens, dim]))
    m.store("root", np.float32(np.sqrt(each)))

    def norm(v, name):
        return m.node("LayerNormalization", [v, m.store(name + "g", np.ones(dim, np.float32)), m.store(name + "b", np.zeros(dim, np.float32))], name)

    for l in range(layers):
        p = f"l{l}_"
        a, parts = norm(x, p + "n1"), []
        for c, perm in (("q", [0, 2, 1, 3]), ("k", [0, 2, 3, 1]), ("v", [0, 2, 1, 3])):
            v = m.node("MatMul", [a, m.weight(p + "w" + c, dim, dim)], p + c + "0")
            parts.append(m.node("Transpose", [m.node("Reshape", [v, "split"], p + c + "1")], p + c, perm=perm))
        s = m.node("Div", [m.node("MatMul", parts[:2], p + "s"), "root"], p + "s1")
        s = m.node("MatMul", [m.node("Softmax", [s], p + "a", axis=-1), parts[2]], p + "c")
        s = m.node("Reshape", [m.node("Transpose", [s], p + "c1", perm=[0, 2, 1, 3]), "join"], p + "c2")
        x = m.node("Add", [x, m.node("MatMul", [s, m.weight(p + "wo", dim, dim)], p + "o")], p + "r")
        f = m.node("MatMul", [norm(x, p + "n2"), m.weight(p + "w1", dim, 4 * dim)], p + "f")
        f = m.node("MatMul", [m.node("Relu", [f], p + "f1"), m.weight(p + "w2", 4 * dim, dim)], p + "f2")
        x = m.node("Add", [x, f], p + "r2")
    m.save(path, x)


def dense(path, layers, dim, batch):
    m, x = Model([batch, dim]), "x"
    for l in range(layers):
        x = m.node("Gemm", [x, m.weight(f"w{l}", dim, dim), m.weight(f"b{l}", dim, scale=0.1)], f"g{l}", transB=1)
        x = m.node("Relu", [x], f"r{l}")
    m.save(path, x)


def convolutions(path, layers, channels, size):
    m = Model([1, 3, size, size])
    x = m.node("Conv", ["x", m.weight("k", channels, 3, 3, 3)], "c", pads=[1, 1, 1, 1])
    for l in range(layers):
        k = m.weight(f"k{l}", channels, channels, 3, 3, scale=1 / np.sqrt(9 * channels))
        y = m.node("Conv", [x, k, m.weight(f"b{l}", channels, scale=0.1)], f"c{l}", pads=[1, 1, 1, 1])
        x = m.node("Add", [x, m.node("Relu", [y], f"r{l}")], f"a{l}")
    m.save(path, x)


# name, how it is made, and whether the costs in crates/dyne-split/src/schedule.rs were fitted to it
MODELS = [
    ("transformer, 12 layers of 768, 128 tokens", transformer, (12, 768, 128, 12), True),
    ("transformer, 6 layers of 1024, 64 tokens", transformer, (6, 1024, 64, 16), False),
    ("dense, 24 layers of 2048, 1 input", dense, (24, 2048, 1), True),
    ("dense, 24 layers of 2048, 32 inputs", dense, (24, 2048, 32), False),
    ("convolutions, 40 layers of 256, 16 x 16", convolutions, (40, 256, 16), True),
    ("convolutions, 24 layers of 192, 48 x 48", convolutions, (24, 192, 48), False),
]

# name, kind, grid, steps, coefficients, bytes of state per point, and whether the costs in grid_schedule.rs were fitted to it
PROBLEMS = [
    ("heat, 4096 x 4096, 32 steps", "heat", "4096, 4096", 32, "alpha = 0.2", 8, True),
    ("heat, 192 x 192 x 400, 32 steps", "heat", "192, 192, 400", 32, "alpha = 0.1", 8, True),
    ("wave, 2048 x 4096, 32 steps", "wave", "2048, 4096", 32, "c = 0.5", 16, True),
    ("wave, 160 x 192 x 256, 24 steps", "wave", "160, 192, 256", 24, "c = 0.4", 16, False),
    ("heat, 1500 x 9000, 40 steps", "heat", "1500, 9000", 40, "alpha = 0.15", 8, False),
    ("airflow (lattice Boltzmann), 64 x 64 x 128, 8 steps", "lbm", "64, 64, 128", 8, "tau = 0.8", 152, True),
    ("airflow, 96 x 80 x 72, 12 steps", "lbm", "96, 80, 72", 12, "tau = 0.7", 152, False),
]


def seconds(text):
    number, unit = text.split()
    return float(number) * {"ms": 1e-3, "s": 1, "min": 60, "h": 3600}[unit]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dyne", default="target/release/dyne")
    p.add_argument("--folder", default="target/parts-in-turns", type=pathlib.Path)
    p.add_argument("--runs", default=5, type=int)
    p.add_argument("--devices", default=1, type=int)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    models = []
    for k, (name, make, sizes, fitted) in enumerate(MODELS):
        path = a.folder / f"m{k}.onnx"
        if not path.exists():
            make(path, *sizes)
        models.append((name, path, fitted, path.with_suffix(".onnx.data").stat().st_size))
    for k, (name, kind, grid, steps, coefficients, bytes_per_point, fitted) in enumerate(PROBLEMS):
        path = a.folder / f"p{k}.toml"
        path.write_text(f'[problem]\nkind = "{kind}"\ngrid = [{grid}]\nspacing = 1\ndt = 1\nsteps = {steps}\n\n[coefficients]\n{coefficients}\n')
        models.append((name, path, fitted, int(np.prod([int(n) for n in grid.split(",")])) * bytes_per_point))

    def forget():
        try:
            pathlib.Path("/proc/sys/vm/drop_caches").write_text("3")
            return True
        except OSError:
            return False

    def dyne(*args):
        r = subprocess.run([a.dyne, *map(str, args)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stdout + r.stderr)
        return r.stdout

    def speeds():
        """The speeds of this computer while as many devices compute on it at the same time as the run has."""
        several = [subprocess.Popen([a.dyne, "measure", str(models[0][1]) + ".data"], stdout=subprocess.PIPE, text=True) for _ in range(a.devices)]
        said = [dict(re.findall(r"(flops|storage_bytes_per_s): (\d+)", p.communicate()[0])) for p in several]
        return {key: min(int(s[key]) for s in said) for key in ("flops", "storage_bytes_per_s")}

    cold = forget()
    print(f"files read from the disk in every run: {'yes' if cold else 'not known'}; {a.runs} runs each, the median; the speeds are measured before each row, {a.devices} at a time\n")
    print("| model or problem | speeds: operations, storage | weights or state | memory of a device | devices x turns | estimated | measured (range) | estimated / measured | waiting for parts | computing | peak memory |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, path, fitted, weights in models:
        memory = weights // 4
        speed = speeds()
        lines = "".join(f"    {key}: {value}\n" for key, value in speed.items())
        ids = [f"d{i}" for i in range(a.devices)]
        text = f"networks:\n  - {{id: lan, kind: wired, bandwidth_bps: 1e10, latency_s: 0.00005, devices: [{', '.join(ids)}]}}\ndevices:\n"
        text += "".join(f"  - id: {d}\n    class: cpu\n    memory_bytes: {memory}\n{lines}" for d in ids)
        device_map = a.folder / "device.yaml"
        device_map.write_text(text)
        out = a.folder / (path.stem + "-out")
        r = subprocess.run([a.dyne, "partition", path, "--devices", device_map, "--parts", "auto", "-o", out], capture_output=True, text=True)
        if r.returncode:
            print(f"| {name} | | {weights / 1e6:.0f} MB | {memory / 1e6:.0f} MB | does not run: {json.loads(r.stderr.splitlines()[-1])['message']} |" + " |" * 6, flush=True)
            continue
        plan = json.loads((out / "schedule.json").read_text())
        estimate = (plan["estimate"]["total_ns"] - plan["estimate"]["network_ns"]) * 1e-9
        runs = []
        for _ in range(a.runs):
            forget()
            r = subprocess.Popen([a.dyne, "run", str(out)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            peak = peak_of(r)
            said = r.stdout.read()
            _, status, used = __import__("os").wait4(r.pid, 0)
            r.returncode = status
            if status:
                sys.exit(said)
            total, computing, waiting = map(seconds, re.search(r"measured time: (\S+ \S+) \(computing (\S+ \S+), waiting for parts to load(?: and store)? (\S+ [a-z]+)", said).groups())
            runs.append((total, computing, waiting, peak[0] or used.ru_maxrss * (1 if sys.platform == "darwin" else 1024)))
        total, computing, waiting, peak = (statistics.median(r[i] for r in runs) for i in range(4))
        low, high = min(r[0] for r in runs), max(r[0] for r in runs)
        print(f"| {name}{' (fitted)' if fitted else ''} | {speed['flops'] / 1e9:.0f} G/s, {speed['storage_bytes_per_s'] / 1e9:.1f} GB/s | {weights / 1e6:.0f} MB | {memory / 1e6:.0f} MB | {len(plan['devices'])} x {plan['parts'] // len(plan['devices'])}{f", {plan['steps_per_load']} steps per load" if 'steps_per_load' in plan else ''} | {estimate:.2f} s "
              f"| {total:.2f} s ({low:.2f} to {high:.2f}) | {estimate / total:.2f} | {waiting:.2f} s | {computing:.2f} s | {peak / 1e6:.0f} MB |", flush=True)


if __name__ == "__main__":
    main()
