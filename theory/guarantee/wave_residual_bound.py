"""Error bound for the wave equation when a region leaves a residual each step (GitHub issue #329).

Written by an AI assistant (Claude Code, the scheduled night run), 2026-12-13. The heat-equation version is
residual_bound.py (issues #159, #197); it uses ||Phi||_inf <= 1, which the wave scheme does not have. The wave scheme
conserves a discrete energy instead, and the bound below is stated in that energy.

Scheme (crates/wave2d-actor; wave2d.py's actor_step): u^{n+1} = 2 u^n - u^{n-1} - nu^2 A u^n, with A = minus the
5-point Laplacian times h^2 and nu = c dt / h the Courant number. Edges: fixed value (A acts on the interior points)
or zero gradient (mirror point; A is then symmetric in the inner product <x, y>_W = sum w_i x_i y_i with trapezoid
weights w = 1 inside, 1/2 on an edge, 1/4 at a corner). The absorbing edge is not covered (no conserved energy).

Statement. Let the computed sequence satisfy u^{n+1} = 2 u^n - u^{n-1} - nu^2 A u^n + rho^n, where rho^n is the defect
the step leaves (a learned or approximate region: its values minus the scheme's values from the same previous fields),
and let v be the exact sequence (rho = 0). For the error e = u - v put d^n = e^{n+1} - e^n and
    E^n = ||d^n||_W^2 + nu^2 <A e^{n+1}, e^n>_W.
If nu^2 lambda_max(A) < 4 (the stability limit; lambda_max <= 8, with equality for zero-gradient edges, so this holds
for every nu < 1/sqrt(2)), then with
kappa = sqrt(1 - nu^2 lambda_max / 4) > 0:
    sqrt(E^n) <= sqrt(E^0) + (1 / kappa) * sum_{k=1..n} ||rho^k||_W.
Proof. The error satisfies e^{n+1} - 2 e^n + e^{n-1} = -nu^2 A e^n + rho^n. Take the W-inner product with
e^{n+1} - e^{n-1} = d^n + d^{n-1}: the left side gives ||d^n||^2 - ||d^{n-1}||^2; since A is W-symmetric, the A term
gives -nu^2 (<A e^n, e^{n+1}> - <A e^{n-1}, e^n>). Hence E^n - E^{n-1} = <rho^n, d^n + d^{n-1}>_W (with rho = 0 the
energy is conserved exactly). With s = (e^{n+1} + e^n) / 2, <A e^{n+1}, e^n> = <A s, s> - <A d, d> / 4, so
E^n = <(I - nu^2 A / 4) d, d>_W + nu^2 <A s, s>_W >= kappa^2 ||d^n||_W^2. Then
E^n - E^{n-1} <= ||rho^n||_W (sqrt(E^n) + sqrt(E^{n-1})) / kappa; divide by sqrt(E^n) + sqrt(E^{n-1}).
For the field itself: E^n >= nu^2 <A s, s> >= nu^2 lambda_min ||s||^2 and e^{n+1} = s^n + d^n / 2, so
    ||e^{n+1}||_W <= sqrt(E^n) * (1 / (nu sqrt(lambda_min)) + 1 / (2 kappa)).
With fixed-value edges lambda_min > 0 and the field error grows at most linearly in n for a bounded defect (the
constant is large, about 1 / (nu * pi * sqrt(2) / (N - 1)) on an N x N grid, because the slowest mode is slow).
With zero-gradient edges lambda_min = 0: the constant field is a mode that does not oscillate, and a constant defect
delta gives e^n = delta * n (n + 1) / 2, quadratic in n. No bound linear in n holds for the field there; the energy
bound still holds and is reached up to the factor kappa: for the constant mode sqrt(E^n) - sqrt(E^0) equals
sum ||rho||_W exactly.

Checks (numpy only; run from the repository root):
  1. A is W-symmetric and nonnegative on 40 x 40 grids with both edges; lambda_max < 8.
  2. For nu in {0.3, 0.5, 0.7} and both edges, 300 steps of actor_step with random defects of size delta on a
     12 x 12 block (a "learned region"), from a random initial error and from zero: the energy and field bounds hold
     at every step, and the energy is conserved to rounding when the defect is zero.
  3. Sharp cases: with zero-gradient edges a constant defect gives exactly delta * n (n + 1) / 2 and reaches the
     energy bound up to kappa; just above the limit (nu^2 lambda_max > 4) the energy is not a norm
     (I - nu^2 A / 4 has a negative eigenvalue).

Usage:
  python theory/guarantee/wave_residual_bound.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave2d import actor_step  # noqa: E402

N = 40
STEPS = 300
DELTA = 1e-3
NUS = (0.3, 0.5, 0.7)
BCS = ('dirichlet', 'zero_grad')
REL = 1e-9  # rounding allowance, relative to the size of the bound


def weights(n, bc):
    w = np.ones((n, n))
    if bc == 'dirichlet':
        w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = 0.0  # edge points are not unknowns
    else:
        w[0, :] *= 0.5
        w[-1, :] *= 0.5
        w[:, 0] *= 0.5
        w[:, -1] *= 0.5
    return w


def a_apply(x, bc):
    """A x, taken from the actor's own update: with nu = 1 and u^{n-1} = 0, actor_step gives 2 x - A x."""
    return 2.0 * x - actor_step(x, np.zeros_like(x), 1.0, bc)


def a_matrix(n, bc):
    w = weights(n, bc)
    idx = np.flatnonzero(w.ravel() > 0)
    a = np.zeros((idx.size, idx.size))
    for c, k in enumerate(idx):
        x = np.zeros(n * n)
        x[k] = 1.0
        a[:, c] = a_apply(x.reshape(n, n), bc).ravel()[idx]
    return a, w.ravel()[idx]


def spectrum(n, bc):
    """Eigenvalues of A (through the symmetric form W^{1/2} A W^{-1/2}) and the W-asymmetry of A."""
    a, w = a_matrix(n, bc)
    wa = w[:, None] * a
    asym = np.max(np.abs(wa - wa.T))
    sq = np.sqrt(w)
    lam = np.linalg.eigvalsh((sq[:, None] * a) / sq[None, :])
    return lam, asym


def wnorm(x, w):
    return float(np.sqrt(np.sum(w * x * x)))


def energy(e1, e0, nu, bc, w):
    d = e1 - e0
    return float(np.sum(w * d * d) + nu * nu * np.sum(w * a_apply(e1, bc) * e0))


def run(nu, bc, lam, rng, delta, init, constant=False):
    """Inject defects through the actor's update; check both bounds at every step. Returns the worst ratios."""
    w = weights(N, bc)
    lmin, lmax = (lam[0], lam[-1])
    kappa = np.sqrt(1.0 - nu * nu * lmax / 4.0)
    block = np.zeros((N, N), dtype=bool)
    block[14:26, 8:20] = True
    if constant:
        block[:, :] = True
    e0 = np.zeros((N, N))
    e1 = np.zeros((N, N))
    if init:
        e0 = rng.uniform(-delta, delta, (N, N)) * (w > 0)
        e1 = e0 + rng.uniform(-delta, delta, (N, N)) * (w > 0) * nu
    sqrt_e0 = np.sqrt(max(energy(e1, e0, nu, bc, w), 0.0))
    acc = 0.0
    worst_energy = 0.0
    worst_field = 0.0
    for n in range(1, STEPS + 1):
        if constant:
            rho = np.full((N, N), delta)
        else:
            rho = np.where(block, rng.uniform(-delta, delta, (N, N)), 0.0) * (w > 0)
        e2 = actor_step(e1, e0, nu, bc) + rho
        acc += wnorm(rho, w)
        e0, e1 = e1, e2
        en = energy(e1, e0, nu, bc, w)
        bound = sqrt_e0 + acc / kappa
        worst_energy = max(worst_energy, np.sqrt(max(en, 0.0)) / bound if bound > 0 else 0.0)
        if np.sqrt(max(en, 0.0)) > bound * (1 + REL) + 1e-300:
            raise AssertionError(f"energy bound broken: nu={nu} {bc} step {n}")
        if lmin > 0:
            fb = bound * (1.0 / (nu * np.sqrt(lmin)) + 1.0 / (2.0 * kappa))
            worst_field = max(worst_field, wnorm(e1, w) / fb)
            if wnorm(e1, w) > fb * (1 + REL):
                raise AssertionError(f"field bound broken: nu={nu} {bc} step {n}")
    return worst_energy, worst_field, e1, acc, sqrt_e0, energy(e1, e0, nu, bc, w)


def main():
    rng = np.random.default_rng(329)
    ok = True
    spec = {}
    for bc in BCS:
        lam, asym = spectrum(N, bc)
        spec[bc] = lam
        good = asym < 1e-12 and lam[0] > -1e-12 and lam[-1] <= 8.0 + 1e-12
        ok &= good
        print(f"A on {N}x{N}, {bc:9s}: W-asymmetry {asym:.1e}, lambda in [{lam[0]:.3e}, {lam[-1]:.6f}], "
              f"limit nu = {2 / np.sqrt(lam[-1]):.6f}  {'ok' if good else 'FAIL'}")

    for bc in BCS:
        for nu in NUS:
            for init in (False, True):
                we, wf, *_ = run(nu, bc, spec[bc], rng, DELTA, init)
                field = f", field / bound {wf:.3f}" if spec[bc][0] > 1e-12 else ", field: no linear bound (lambda_min = 0)"
                print(f"defects on a block, nu={nu}, {bc:9s}, initial error {'yes' if init else 'no '}: "
                      f"sqrt(E) / bound at most {we:.3f}{field}")
            # with no defect the energy is conserved to rounding
            w = weights(N, bc)
            e0 = rng.uniform(-1, 1, (N, N)) * (w > 0)
            e1 = e0 + 0.1 * rng.uniform(-1, 1, (N, N)) * (w > 0)
            first = energy(e1, e0, nu, bc, w)
            for _ in range(STEPS):
                e0, e1 = e1, actor_step(e1, e0, nu, bc)
            drift = abs(energy(e1, e0, nu, bc, w) - first) / first
            ok &= drift < 1e-10
            print(f"no defect, nu={nu}, {bc:9s}: energy drift {drift:.1e} after {STEPS} steps "
                  f"{'ok' if drift < 1e-10 else 'FAIL'}")

    # sharp case 1: zero gradient, constant defect -> quadratic growth, energy bound reached up to kappa
    nu = 0.5
    lam = spec['zero_grad']
    kappa = np.sqrt(1.0 - nu * nu * lam[-1] / 4.0)
    _, _, e, acc, s0, en = run(nu, 'zero_grad', lam, rng, DELTA, False, constant=True)
    exact = DELTA * STEPS * (STEPS + 1) / 2.0
    quad = np.max(np.abs(e - exact)) <= 1e-9 * exact
    reach = abs((np.sqrt(en) - s0) - acc) <= 1e-9 * acc
    ok &= quad and reach
    print(f"worst case, zero gradient, constant defect {DELTA}: error after {STEPS} steps {e[0, 0]:.6f} "
          f"(delta n (n+1) / 2 = {exact:.6f}) {'ok' if quad else 'FAIL'}; sqrt(E) gain equals the sum of defects "
          f"{'ok' if reach else 'FAIL'} (bound is this divided by kappa = {kappa:.4f})")

    # sharp case 2: just above the limit the energy is not a norm
    for bc in BCS:
        lmax = spec[bc][-1]
        nu_star = 2.0 / np.sqrt(lmax)
        above = nu_star * (1 + 1e-3)
        neg = 1.0 - above * above * lmax / 4.0
        ok &= neg < 0
        print(f"just above the limit, {bc:9s}: nu = {above:.6f} > {nu_star:.6f} gives 1 - nu^2 lambda_max / 4 = "
              f"{neg:.2e} {'ok (energy indefinite)' if neg < 0 else 'FAIL'}")

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
