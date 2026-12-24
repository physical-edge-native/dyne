"""Does the learned step's measured interface response explain the gap between the predicted and measured stability
limits of mixed chains? (issue #526; the limits are from #520, the response from #522.)

The one-step map of a chain L a | F k | L b with Dirichlet ends, as `checker.Model` builds it: the classical points
take the explicit update u + r(left - 2u + right); the learned interiors solve backward Euler exactly; the learned
end point next to a classical block takes, here, u + c * (explicit target - u). c = 1 is the checker's map; #522
measured the learned end point's response at g = 0.5145 * eps against r * eps = 0.55 * eps, so c = 0.5145 / 0.55.
r* is where the spectral radius first exceeds 1 (scan, then bisection), as `checker.critical_r` does.

Hypotheses on #526, written before coding: FIT-H0 (c = 1 reproduces the checker to 1e-4), FIT-H1 (the measured c
moves r* toward the measured limit for every k), FIT-H2 (reported: residuals, and the best single c).

    python3 theory/guarantee/measured_interface.py

Needs numpy. Written by an AI assistant (Claude Code), 2026-12-25.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# (a, k, b) and the measured limit r_obs from #520 (docs/2026-12-24-g4-mixed-limit-sim.md)
CASES = [((31, 3, 31), 0.5572), ((30, 4, 31), 0.5426), ((30, 5, 30), 0.5297), ((28, 8, 29), 0.5132)]
C_MEASURED = 0.5145 / 0.55
TOL = 1e-9


def step_matrix(blocks, r, c):
    """The one-step map as a matrix. blocks = [('learned'|'fd', start, end)], end exclusive."""
    n = blocks[-1][2]
    M = np.zeros((n, n))
    for col in range(n):
        u = np.zeros(n)
        u[col] = 1.0
        expl = np.zeros(n)
        expl[1:n - 1] = u[1:n - 1] + r * (u[:-2] - 2 * u[1:n - 1] + u[2:])
        new = expl.copy()
        new[0] = new[n - 1] = 0.0
        for (t, s, e) in blocks:
            if t != 'learned':
                continue
            fixed = {}
            for p in (s, e - 1):
                if p == 0 or p == n - 1:
                    fixed[p] = 0.0
                else:
                    fixed[p] = u[p] + c * (expl[p] - u[p])
            idx = [i for i in range(s, e) if i not in fixed]
            pos = {i: k for k, i in enumerate(idx)}
            A = np.zeros((len(idx), len(idx)))
            rhs = u[idx].copy()
            for k, i in enumerate(idx):
                A[k, k] = 1 + 2 * r
                for j in (i - 1, i + 1):
                    if j in pos:
                        A[k, pos[j]] = -r
                    else:
                        rhs[k] += r * fixed[j]
            sol = np.linalg.solve(A, rhs)
            for k, i in enumerate(idx):
                new[i] = sol[k]
            for p, v in fixed.items():
                new[p] = v
        M[:, col] = new
    return M


def blocks_of(a, k, b):
    return [('learned', 0, a), ('fd', a, a + k), ('learned', a + k, a + k + b)]


def unstable(blocks, r, c):
    return np.abs(np.linalg.eigvals(step_matrix(blocks, r, c))).max() > 1 + TOL


def critical_r(blocks, c, lo=0.40, hi=0.80, dr=0.005, iters=40):
    prev = lo
    r = lo + dr
    while r <= hi:
        if unstable(blocks, r, c):
            lo, hi = prev, r
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                if unstable(blocks, mid, c):
                    hi = mid
                else:
                    lo = mid
            return 0.5 * (lo + hi)
        prev = r
        r += dr
    return None


def main():
    from checker import critical_r as checker_r
    from mixed_sweep import cfg_of
    print('measured interface response against the stability limits (#526); 65 points, Dirichlet ends')
    h0 = True
    for (a, k, b), _ in CASES:
        mine = critical_r(blocks_of(a, k, b), 1.0)
        theirs = checker_r(cfg_of(['learned', 'fd', 'learned'], [a, k, b]))
        h0 &= abs(mine - theirs) <= 1e-4
        print(f'  c = 1, L{a} | F{k} | L{b}: r* = {mine:.4f} (checker {theirs:.4f})')
    print(f'FIT-H0 c = 1 reproduces the checker to 1e-4: {"held" if h0 else "refuted"}')
    h1 = True
    res = []
    for (a, k, b), obs in CASES:
        r1 = critical_r(blocks_of(a, k, b), 1.0)
        rc = critical_r(blocks_of(a, k, b), C_MEASURED)
        closer = abs(rc - obs) < abs(r1 - obs)
        h1 &= closer
        res.append(rc - obs)
        print(f'  c = {C_MEASURED:.4f}, k = {k}: r* = {rc:.4f} (c = 1: {r1:.4f}; measured {obs:.4f}); '
              f'r* - r_obs = {rc - obs:+.4f}; closer: {"yes" if closer else "no"}')
    print(f'FIT-H1 the measured c moves r* toward the measured limit for every k: {"held" if h1 else "refuted"}')
    # FIT-H2: the best single c, by a scan then a golden-section search on the sum of squared residuals
    def sse(c):
        return sum((critical_r(blocks_of(a, k, b), c) - obs) ** 2 for (a, k, b), obs in CASES)
    cs = np.linspace(0.5, 1.0, 26)
    vals = [sse(c) for c in cs]
    i = int(np.argmin(vals))
    lo, hi = cs[max(i - 1, 0)], cs[min(i + 1, len(cs) - 1)]
    g = (np.sqrt(5) - 1) / 2
    for _ in range(30):
        m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if sse(m1) < sse(m2):
            hi = m2
        else:
            lo = m1
    best = 0.5 * (lo + hi)
    rb = [critical_r(blocks_of(a, k, b), best) - obs for (a, k, b), obs in CASES]
    print(f'FIT-H2 with the measured c = {C_MEASURED:.4f}: residuals {", ".join(f"{x:+.4f}" for x in res)}; '
          f'rms {np.sqrt(np.mean(np.square(res))):.4f}')
    print(f'FIT-H2 best single c = {best:.4f}: residuals {", ".join(f"{x:+.4f}" for x in rb)}; '
          f'rms {np.sqrt(np.mean(np.square(rb))):.4f}')


if __name__ == '__main__':
    main()
