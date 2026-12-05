#!/usr/bin/env python3
"""Compare a 1D run on devices with the simulator's single-device run, bit for bit (issue #269).

The devices publish their part of the field on `dyne/node/<id>/field`
(`{"step", "t", "x0", "x1", "n", "u": [...]}`, values printed with 17 significant digits, which round-trips
a double exactly). `scripts/mqtt_observe.py` writes these messages to `field.csv`
(columns `ts,node,step,t,i,x0,x1,n,u`, with `u` separated by spaces).

This tool takes one step of that record, puts the devices' parts together by global grid index, runs `dyne-sim`
with the same solver on one device, and compares every point bit for bit. The step numbers agree: the firmware
publishes the index of the step it has just completed (`field_every` divides `step + 1`), and `dyne-sim`'s
`--field-csv` records the same index.

Subcommands:
  compare   python scripts/field1d_compare.py compare --record mqtt_log/field.csv \
                --wasm examples/decay1d-actor/target/wasm32-unknown-unknown/release/decay1d_actor.wasm \
                --points 65 --steps 2000 [--step 1999] [--sim target/release/dyne-sim]
            Exit code 0 when every point matches, 1 when any point differs or is missing.
  record-from-sim
            python scripts/field1d_compare.py record-from-sim --field-csv sim_field.csv --out field.csv \
                [--flip node:step:i]
            Writes a `mqtt_observe.py`-style record from a multi-device `dyne-sim --field-csv` file, so the
            comparison can be checked without hardware (`--flip` changes one value by one unit in the last
            place, to check that a difference is caught).

Standard library only. Written by an AI assistant (Claude Code).
"""
import argparse
import csv
import os
import struct
import subprocess
import sys
import tempfile


def read_record(path):
    """{step: {node: (x0, n, [u...])}} from an mqtt_observe field.csv."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            step = int(r["step"])
            u = [float(v) for v in r["u"].split()]
            n = int(r["n"])
            if len(u) != n:
                raise SystemExit(f"node {r['node']} step {step}: n = {n} but {len(u)} values")
            out.setdefault(step, {})[r["node"]] = (float(r["x0"]), n, u)
    return out


def assemble(parts, points, length):
    """Global field {index: u} from the devices' parts; overlapping points must agree bit for bit."""
    h = length / (points - 1)
    field, problems = {}, []
    for node, (x0, n, u) in sorted(parts.items()):
        k0 = round(x0 / h)
        if abs(k0 * h - x0) > 1e-9 * max(1.0, length):
            problems.append(f"node {node}: x0 = {x0!r} is not on the grid of {points} points")
            continue
        for i, v in enumerate(u):
            k = k0 + i
            if k in field and struct.pack("<d", field[k]) != struct.pack("<d", v):
                problems.append(f"point {k}: nodes disagree ({field[k]!r} vs {v!r})")
            field.setdefault(k, v)
    return field, problems


def simulate_single(sim, wasm, points, steps, step):
    """u at every grid point after the given step, from a single-device dyne-sim run."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "single.csv")
        cmd = [sim, "--wasm", wasm, "--nodes", "1", "--points", str(points), "--steps", str(steps),
               "--field-csv", path, "--field-every", "1", "--quiet"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(path):
            raise SystemExit(f"dyne-sim failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
        field = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if int(r["step"]) == step:
                    field[int(r["i"])] = float(r["u"])
    if len(field) != points:
        raise SystemExit(f"dyne-sim gave {len(field)} points at step {step}, expected {points}")
    return field


def cmd_compare(a):
    rec = read_record(a.record)
    if not rec:
        raise SystemExit("the record has no field messages")
    step = a.step if a.step is not None else max(rec)
    if step not in rec:
        raise SystemExit(f"step {step} is not in the record (steps: {sorted(rec)[:5]} …)")
    dev, problems = assemble(rec[step], a.points, a.length)
    ref = simulate_single(a.sim, a.wasm, a.points, a.steps, step)
    missing = sorted(set(ref) - set(dev))
    extra = sorted(set(dev) - set(ref))
    diff = [k for k in sorted(set(ref) & set(dev)) if struct.pack("<d", ref[k]) != struct.pack("<d", dev[k])]
    maxd = max((abs(ref[k] - dev[k]) for k in diff), default=0.0)
    print(f"step {step}: {len(rec[step])} devices, {len(dev)} of {len(ref)} points")
    for p in problems:
        print("  " + p)
    if missing:
        print(f"  missing points: {missing[:10]}{' …' if len(missing) > 10 else ''}")
    if extra:
        print(f"  points outside the grid: {extra[:10]}")
    print(f"  points that differ from the single-device run: {len(diff)}, largest difference {maxd:.3e}")
    for k in diff[:5]:
        print(f"    point {k}: device {dev[k]!r}, simulator {ref[k]!r}")
    ok = not (problems or missing or extra or diff)
    print("PASS (bit-exact)" if ok else "FAIL")
    return 0 if ok else 1


def next_up(v):
    """The next double after v (one unit in the last place, for finite v; Python 3.8 has no math.nextafter)."""
    if v == 0.0:
        return 5e-324
    bits = struct.unpack("<q", struct.pack("<d", v))[0]
    bits += 1 if v > 0 else -1
    return struct.unpack("<d", struct.pack("<q", bits))[0]


def cmd_record_from_sim(a):
    flip = None
    if a.flip:
        n, s, i = (int(x) for x in a.flip.split(":"))
        flip = (n, s, i)
    rows = {}
    with open(a.field_csv, newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["node"]), int(r["step"]))
            rows.setdefault(key, []).append((int(r["i"]), float(r["x"]), float(r["u"])))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ts", "node", "step", "t", "i", "x0", "x1", "n", "u"])
        for (node, step), pts in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            pts.sort()
            us = [u for _, _, u in pts]
            if flip and flip[0] == node and flip[1] == step:
                us[flip[2]] = next_up(us[flip[2]])
            # repr() round-trips a double, as the firmware's %.17g does
            w.writerow(["0", node, step, "", "", repr(pts[0][1]), repr(pts[-1][1]), len(us),
                        " ".join(repr(u) for u in us)])
    print(f"wrote {a.out}: {len(rows)} messages")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="compare a device record with the single-device simulator run")
    c.add_argument("--record", required=True, help="field.csv written by scripts/mqtt_observe.py")
    c.add_argument("--wasm", required=True, help="the solver the devices ran")
    c.add_argument("--points", type=int, required=True, help="grid points of the whole domain")
    c.add_argument("--steps", type=int, required=True, help="steps of the run")
    c.add_argument("--step", type=int, help="step to compare (default: the last one in the record)")
    c.add_argument("--length", type=float, default=1.0, help="domain length (dyne-sim's --length, default 1)")
    exe = ".exe" if os.name == "nt" else ""
    c.add_argument("--sim", default=os.path.join("target", "release", "dyne-sim" + exe), help="dyne-sim binary")
    r = sub.add_parser("record-from-sim", help="make a test record from a multi-device dyne-sim field csv")
    r.add_argument("--field-csv", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--flip", help="node:step:i — change that value by one unit in the last place")
    a = p.parse_args(argv)
    return cmd_compare(a) if a.cmd == "compare" else cmd_record_from_sim(a)


if __name__ == "__main__":
    sys.exit(main())
