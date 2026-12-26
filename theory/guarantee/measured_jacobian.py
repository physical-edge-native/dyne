"""Predict the mixed chains' stability limits from the learned step's measured linearisation (issue #555, G4).

The chains are #520's L a | F k | L b (65 points, h = 1/64, Dirichlet ends). Their one-step map is assembled from:
  - the learned blocks: the measured Jacobian of one learned step (crates/dyne-core/examples/learned_jacobian.rs,
    pinned in theory/guarantee/learned_jacobian.txt): the new block against its points, the interface value and the
    interface gradient, at r = 0.50, 0.51, ..., 0.58;
  - the classical block: the explicit update u + r(left - 2u + right), exactly;
  - dyne-sim's interface coupling: a learned block receives the classical neighbour's edge value and its one-sided
    gradient (u_edge - u_inner) / h; the classical block receives the learned neighbour's edge value.
r* is where the spectral radius first exceeds 1, found by bisection; between the measured grid points the
Jacobians are interpolated linearly in r, entry by entry.

Hypotheses on #555, written before measuring:
  MJ-H0 (check of the assembly): with the idealised learned block (explicit target at the interface end point,
        backward Euler inside, no gradient) the same assembly and interpolation give the checker's r* to 1e-3.
        Reported with it: the same at the exact r (the assembly alone, to 1e-4), so the interpolation's share shows;
  MJ-H1 (pass condition): with the measured linearisation, no fitted parameter, |r* - r_obs| <= 0.005 for every k;
  MJ-H2 (reported): the residuals, against #526's, and r* with the gradient columns set to zero.

    python3 theory/guarantee/measured_jacobian.py [theory/guarantee/learned_jacobian.txt]

Needs numpy. Written by an AI assistant (Claude Code), 2026-12-27.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

POINTS = 65
H = 1.0 / (POINTS - 1)
# (a, k, b) and the measured limit r_obs from #520; #526's predictive residuals with the measured c
CASES = [((31, 3, 31), 0.5572, -0.0124), ((30, 4, 31), 0.5426, -0.0112), ((30, 5, 30), 0.5297, -0.0064),
         ((28, 8, 29), 0.5132, -0.0016)]
RS = [round(0.50 + 0.01 * i, 2) for i in range(9)]


def load(path):
    jac = {}
    for line in open(path, encoding='utf-8'):
        w = line.split()
        if not w or w[0] != 'jac':
            continue
        side, start, n, r = w[1], int(w[2]), int(w[3]), round(float(w[4]), 2)
        vals = np.array([float(x) for x in w[5:]])
        assert vals.size == n * (n + 2), line[:60]
        jac[(side, start, n, r)] = vals.reshape(n, n + 2)
    return jac


def ideal_block(n, left, r):
    """The checker's idealised learned step as an n x (n + 2) Jacobian (points, ghost value, ghost gradient)."""
    J = np.zeros((n, n + 2))
    for col in range(n + 1):
        u = np.zeros(n)
        g = 0.0
        if col < n:
            u[col] = 1.0
        else:
            g = 1.0
        # interface end point: explicit target; fixed end: 0; interior: backward Euler with both ends known
        e, f = (n - 1, 0) if left else (0, n - 1)
        inner = e - 1 if left else e + 1
        v = np.zeros(n)
        v[e] = u[e] + r * (g - 2 * u[e] + u[inner])
        idx = [i for i in range(n) if i not in (e, f)]
        pos = {i: k for k, i in enumerate(idx)}
        A = np.zeros((len(idx), len(idx)))
        rhs = u[idx].copy()
        for k, i in enumerate(idx):
            A[k, k] = 1 + 2 * r
            for j in (i - 1, i + 1):
                if j in pos:
                    A[k, pos[j]] = -r
                elif j == e:
                    rhs[k] += r * v[e]
        sol = np.linalg.solve(A, rhs)
        for k, i in enumerate(idx):
            v[i] = sol[k]
        J[:, col] = v
    return J


def chain_matrix(a, k, b, r, jl, jr):
    """The chain's one-step map from the learned blocks' Jacobians jl (a x (a+2)) and jr (b x (b+2))."""
    n = a + k + b
    M = np.zeros((n, n))
    # classical block: explicit update with its neighbours' edge values
    for i in range(a, a + k):
        M[i, i - 1] += r
        M[i, i] += 1 - 2 * r
        M[i, i + 1] += r
    # left learned block: its points, the ghost u[a], the gradient (u[a+1] - u[a]) / h
    M[0:a, 0:a] += jl[:, :a]
    M[0:a, a] += jl[:, a]
    M[0:a, a + 1] += jl[:, a + 1] / H
    M[0:a, a] -= jl[:, a + 1] / H
    # right learned block: its points, the ghost u[a+k-1], the gradient (u[a+k-1] - u[a+k-2]) / h
    s = a + k
    M[s:n, s:n] += jr[:, :b]
    M[s:n, s - 1] += jr[:, b]
    M[s:n, s - 1] += jr[:, b + 1] / H
    M[s:n, s - 2] -= jr[:, b + 1] / H
    return M


def radius(M):
    return float(np.abs(np.linalg.eigvals(M)).max())


def interpolated(table, r):
    """A block's Jacobian at r from the grid RS, linearly in r, entry by entry."""
    if r <= RS[0]:
        return table[RS[0]]
    if r >= RS[-1]:
        return table[RS[-1]]
    i = min(int((r - RS[0]) / 0.01), len(RS) - 2)
    r0, r1 = RS[i], RS[i + 1]
    t = (r - r0) / (r1 - r0)
    return (1 - t) * table[r0] + t * table[r1]


def critical(rho_at, lo=RS[0], hi=RS[-1], dr=0.0025, iters=40):
    """The first r in [lo, hi] where rho_at(r) exceeds 1 (scan, then bisection); None if none."""
    if rho_at(lo) > 1 + 1e-9:
        return None
    prev, r = lo, lo + dr
    while r <= hi + 1e-12:
        if rho_at(r) > 1 + 1e-9:
            a, b = prev, r
            for _ in range(iters):
                mid = 0.5 * (a + b)
                if rho_at(mid) > 1 + 1e-9:
                    b = mid
                else:
                    a = mid
            return 0.5 * (a + b)
        prev, r = r, r + dr
    return None


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'learned_jacobian.txt')
    jac = load(path)
    from checker import critical_r as checker_r
    from mixed_sweep import cfg_of
    print("the learned step's measured linearisation against the stability limits (#555); 65 points, Dirichlet ends")
    h0 = True
    for (a, k, b), _, _ in CASES:
        exact = critical(lambda r: radius(chain_matrix(a, k, b, r, ideal_block(a, True, r), ideal_block(b, False, r))))
        tl = {r: ideal_block(a, True, r) for r in RS}
        tr = {r: ideal_block(b, False, r) for r in RS}
        interp = critical(lambda r: radius(chain_matrix(a, k, b, r, interpolated(tl, r), interpolated(tr, r))))
        theirs = checker_r(cfg_of(['learned', 'fd', 'learned'], [a, k, b]))
        h0 &= interp is not None and abs(interp - theirs) <= 1e-3
        print(f'  idealised, L{a} | F{k} | L{b}: r* = {interp:.4f} from the r grid, {exact:.4f} at the exact r; '
              f'checker {theirs:.4f}')
    print(f"MJ-H0 the assembly with the idealised block, from the r grid, gives the checker's r* to 1e-3: "
          f'{"held" if h0 else "refuted"}')
    h1 = True
    res = []
    for (a, k, b), obs, old in CASES:
        tl = {r: jac[('left', 0, a, r)] for r in RS}
        tr = {r: jac[('right', a + k, b, r)] for r in RS}
        rho = lambda r: radius(chain_matrix(a, k, b, r, interpolated(tl, r), interpolated(tr, r)))  # noqa: E731
        r_m = critical(rho)
        grad = max(float(np.abs(tl[r][:, -1]).max()) for r in RS)
        alone = [float(np.abs(np.linalg.eigvals(tl[r][:, :a])).max()) for r in (RS[0], RS[-1])]
        if r_m is None:
            h1 = False
            print(f'  measured, L{a} | F{k} | L{b}: no limit in {RS[0]}..{RS[-1]}: the chain\'s spectral radius is '
                  f'{rho(RS[0]):.4f} at r = {RS[0]} and {rho(RS[-1]):.4f} at {RS[-1]} (r_obs {obs:.4f}); the left learned '
                  f'block alone has {alone[0]:.4f} and {alone[1]:.4f}; largest gradient column entry {grad:.1e}')
            continue
        d = r_m - obs
        h1 &= abs(d) <= 0.005
        res.append(d)
        print(f'  measured, L{a} | F{k} | L{b}: r* = {r_m:.4f}; r_obs {obs:.4f}; r* - r_obs = {d:+.4f} '
              f'(#526 with the measured c: {old:+.4f})')
    print(f'MJ-H1 the measured linearisation predicts every limit within 0.005: {"held" if h1 else "refuted"}')
    if res:
        print(f'MJ-H2 residuals {", ".join(f"{x:+.4f}" for x in res)}; rms {np.sqrt(np.mean(np.square(res))):.4f} '
              f'(#526 with the measured c: rms 0.0090)')
    else:
        print('MJ-H2 no residuals: the fresh-start linearisation is unstable at every r measured, while the simulator '
              'is stable below r_obs')


if __name__ == '__main__':
    main()
