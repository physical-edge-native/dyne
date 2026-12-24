"""The stability limit of mixed classical and learned 1D chains in dyne-sim, against the checker's prediction (issue #520).

Each configuration L a | F k | L b runs in dyne-sim with heat1d-actor on the middle node and heat1d-pinn-actor on
nodes 0 and 2 (65 points, Dirichlet ends, alpha = 1, r = alpha*dt/h^2 with h = 1/64). A run is **unstable** when
max|u| at the last recorded step exceeds 10 times its initial maximum, or is not finite.

Modes:
  bracket  run one configuration at two values of r and print bounded/unstable for each
           (CI step 75: k = 3 at r = 0.55 and 0.58, 2000 steps).
  bisect   find each configuration's limit to 0.001 by bisection between a bounded and an unstable r
           (the recorded run of #520: 20 000 steps, a few hours).

Usage (from the repository root):
  python3 theory/guarantee/mixed_limit_sim.py bracket --sim target/release/dyne-sim --fd <heat1d_actor.wasm>
      --learned <heat1d_pinn_actor.wasm> --weights 31,3,31 --steps 2000 --r 0.55 0.58
  python3 theory/guarantee/mixed_limit_sim.py bisect ... --weights 31,3,31 --steps 20000 --lo 0.53 --hi 0.57

Written by an AI assistant (Claude Code), 2026-12-24.
"""
import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

POINTS = 65


def predicted(weights):
    """The checker's r* for L a | F k | L b (None without numpy)."""
    try:
        from checker import critical_r
        from mixed_sweep import cfg_of
    except ImportError:
        return None
    return critical_r(cfg_of(['learned', 'fd', 'learned'], weights))


def run(sim, fd, learned, weights, r, steps):
    """One dyne-sim run: (initial max|u|, final max|u|)."""
    h = 1.0 / (POINTS - 1)
    dt = r * h * h
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'field.csv')
        cmd = [sim, '--wasm', fd, '--wasm-node', f'0={learned}', '--wasm-node', f'2={learned}', '--nodes', '3',
               '--weights', ','.join(str(w) for w in weights), '--points', str(POINTS), '--steps', str(steps),
               '--dt', repr(dt), '--alpha', '1', '--ram-cap-kb', '100000', '--allow-unstable', '--quiet',
               '--field-csv', path, '--field-every', str(max(1, steps // 10))]
        # dyne-sim exits with a nonzero status when the field is not finite: that run counts as unstable
        done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not os.path.exists(path):
            raise RuntimeError(f'dyne-sim wrote no field (exit status {done.returncode})')
        by = {}
        with open(path, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                u = float(row['u'])
                by.setdefault(int(row['step']), []).append(abs(u) if math.isfinite(u) else math.inf)
    return max(by[min(by)]), max(by[max(by)])


def unstable(first, last):
    return not math.isfinite(last) or last > 10.0 * first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['bracket', 'bisect'])
    ap.add_argument('--sim', required=True)
    ap.add_argument('--fd', required=True)
    ap.add_argument('--learned', required=True)
    ap.add_argument('--weights', required=True, help='a,k,b: points of the left learned, classical and right learned nodes')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--r', type=float, nargs='*', default=[])
    ap.add_argument('--lo', type=float)
    ap.add_argument('--hi', type=float)
    ap.add_argument('--tol', type=float, default=0.001)
    a = ap.parse_args()
    w = [int(x) for x in a.weights.split(',')]
    assert len(w) == 3 and sum(w) == POINTS, 'three nodes, 65 points'
    name = f'L{w[0]} | F{w[1]} | L{w[2]}'
    rs = predicted(w)
    head = f'{name}, {a.steps} steps' + (f', predicted r* = {rs:.4f}' if rs is not None else '')
    if a.mode == 'bracket':
        print(head)
        for r in a.r:
            first, last = run(a.sim, a.fd, a.learned, w, r, a.steps)
            print(f'  r = {r:.4f}: max|u| {first:.3g} -> {last:.3g}: {"unstable" if unstable(first, last) else "bounded"}')
        return
    lo, hi = a.lo, a.hi
    print(head, flush=True)
    for r, want in ((lo, False), (hi, True)):
        first, last = run(a.sim, a.fd, a.learned, w, r, a.steps)
        got = unstable(first, last)
        print(f'  r = {r:.4f}: {"unstable" if got else "bounded"} ({first:.3g} -> {last:.3g})', flush=True)
        if got != want:
            print(f'  the starting bracket does not hold at r = {r:.4f}; stopping')
            return
    while hi - lo > a.tol:
        mid = round((lo + hi) / 2, 6)
        first, last = run(a.sim, a.fd, a.learned, w, mid, a.steps)
        got = unstable(first, last)
        print(f'  r = {mid:.4f}: {"unstable" if got else "bounded"} ({first:.3g} -> {last:.3g})', flush=True)
        if got:
            hi = mid
        else:
            lo = mid
    line = f'  limit between {lo:.4f} (bounded) and {hi:.4f} (unstable)'
    if rs is not None:
        line += f'; r_obs = {(lo + hi) / 2:.4f}, r_obs - r* = {(lo + hi) / 2 - rs:+.4f}'
    print(line)


if __name__ == '__main__':
    main()
