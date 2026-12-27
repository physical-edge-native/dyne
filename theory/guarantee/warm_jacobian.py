"""The mixed chains' stability limits from the warm learned actor's linearisation (issue #559, G4).

crates/dyne-core/examples/learned_warm_jacobian.rs runs each of #520's chains L a | F k | L b in-process, as
dyne-sim does, for W = 2000 steps, then finite-differences one whole chain step with the learned actors' history
frozen at step W. Each of its lines holds a 65 x 65 matrix. This script reduces a line to the matrix's spectral
radius and dominant eigenvalue, and tests the hypotheses written on #559 before the runs:

  WJ-H1: at r = 0.50, where the simulator is stable for all four chains, the radius is below 1 for all four;
  WJ-H2 (the prediction, no fitted parameter): the r where the radius crosses 1, interpolated linearly on the
         0.01 grid, is within 0.005 of the measured limit r_obs for every chain;
  WJ-H3 (reported): the residuals, and how far the field still changes per step at step W.

    python3 theory/guarantee/warm_jacobian.py reduce RAW...      # raw example lines -> table rows (stdout)
    python3 theory/guarantee/warm_jacobian.py check RAW          # one raw line against the pinned row
    python3 theory/guarantee/warm_jacobian.py [TABLE]            # the hypotheses from the pinned table

The table is theory/guarantee/warm_jacobian.txt. Needs numpy. Written by an AI assistant (Claude Code), 2026-12-27.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, 'warm_jacobian.txt')
POINTS = 65
# (a, k, b) and the simulator's measured limit r_obs from #520
CASES = [((31, 3, 31), 0.5572), ((30, 4, 31), 0.5426), ((30, 5, 30), 0.5297), ((28, 8, 29), 0.5132)]
TOL = 0.005
# #520's instability test: max|u| above 10 times its initial maximum (1); such a row's matrix is not used
DIVERGED = 10.0


# the slow mode's exact one-step factor under the explicit update, 1 - 4 r sin^2(pi h / 2), for reference
def slow_factor(r):
    return 1.0 - 4.0 * r * np.sin(np.pi / (POINTS - 1) / 2.0) ** 2


def reduce_line(line):
    """A raw `wjac` line -> a table row `wrho a k b r W max|u| change rho re im`."""
    f = line.split()
    assert f[0] == 'wjac', line[:40]
    a, k, b, r, w = f[1], f[2], f[3], f[4], f[5]
    max_u, change = float(f[6]), float(f[7])
    if not (max_u <= DIVERGED):
        return f'wrho {a} {k} {b} {r} {w} {max_u:.3e} {change:.3e} diverged'
    jac = np.array([float(x) for x in f[8:]]).reshape(POINTS, POINTS)
    ev = np.linalg.eigvals(jac)
    top = ev[np.argmax(np.abs(ev))]
    # report the eigenvalue of the pair with the non-negative imaginary part
    im = abs(top.imag)
    return f'wrho {a} {k} {b} {r} {w} {max_u:.3e} {change:.3e} {abs(top):.6f} {top.real:+.6f} {im:.6f}'


def load(path):
    rows = {}
    for line in open(path):
        if not line.startswith('wrho '):
            continue
        f = line.split()
        rho = float('inf') if f[8] == 'diverged' else float(f[8])
        rows[(int(f[1]), int(f[2]), int(f[3]), f[4])] = (float(f[6]), float(f[7]), rho)
    return rows


def crossing(rs, rhos):
    """The first r where rho reaches 1, interpolated linearly (a diverged row counts as reaching 1 at its r);
    None if it stays below or starts above."""
    if rhos[0] >= 1.0:
        return None
    for i in range(1, len(rs)):
        if rhos[i] == float('inf'):
            return rs[i]
        if rhos[i] >= 1.0:
            return rs[i - 1] + (1.0 - rhos[i - 1]) * (rs[i] - rs[i - 1]) / (rhos[i] - rhos[i - 1])
    return None


def main():
    args = sys.argv[1:]
    if args and args[0] == 'reduce':
        print('# the warm linearisation (#559), reduced: a k b r W max|u| max|u(W+1)-u(W)| rho re im '
              '(rho = spectral radius of the frozen-history chain step; re, im = its dominant eigenvalue)')
        for p in args[1:]:
            for line in open(p):
                if line.startswith('wjac '):
                    print(reduce_line(line))
        return
    if args and args[0] == 'check':
        got = [reduce_line(l) for l in open(args[1]) if l.startswith('wjac ')]
        want = {' '.join(l.split()[:6]): l.strip() for l in open(TABLE) if l.startswith('wrho ')}
        ok = len(got) == 1 and want.get(' '.join(got[0].split()[:6])) == got[0]
        print(got[0] if got else '(no line)')
        print('warm-jac check: ' + ('PASS' if ok else 'FAIL'))
        sys.exit(0 if ok else 1)
    rows = load(args[0] if args else TABLE)
    rs = sorted({key[3] for key in rows})
    h1, h2 = True, True
    print('chain           r*(warm)  r_obs   residual  rho at r = ' + ' '.join(rs))
    for (a, k, b), obs in CASES:
        rhos = [rows[(a, k, b, r)][2] for r in rs]
        cr = crossing([float(r) for r in rs], rhos)
        h1 = h1 and rhos[0] < 1.0
        if cr is None:
            h2 = False
            res = 'none'
            crs = 'none'
        else:
            h2 = h2 and abs(cr - obs) <= TOL
            res = f'{cr - obs:+.4f}'
            crs = f'{cr:.4f}'
        print(f'L{a} | F{k} | L{b}  {crs:>8}  {obs:.4f}  {res:>8}  '
              + ' '.join('div.  ' if x == float('inf') else f'{x:.4f}' for x in rhos))
    print('slow mode\'s exact factor          ' + ' '.join(f'{slow_factor(float(r)):.4f}' for r in rs))
    for (a, k, b), _ in CASES:
        r0 = rs[0]
        mu, ch = rows[(a, k, b, r0)][0], rows[(a, k, b, r0)][1]
        print(f'  L{a} | F{k} | L{b} at r = {r0}, step W: max|u| = {mu:.3e}, change per step = {ch:.3e}')
    print(f'WJ-H1 (the warm radius is below 1 at r = {rs[0]} for every chain): ' + ('held' if h1 else 'refuted'))
    print(f'WJ-H2 (the warm crossing is within {TOL} of r_obs for every chain): ' + ('held' if h2 else 'refuted'))


if __name__ == '__main__':
    main()
