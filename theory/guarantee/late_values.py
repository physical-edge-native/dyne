#!/usr/bin/env python3
"""Growth per step of explicit heat conduction and of the wave equation when a cut's values are late (issue #642).

A chain of 16 points with fixed ends is cut in the middle, and every message over the cut is D steps late. Printed is the
spectral radius of one step, written as a matrix on the values of the last steps: above 1, almost every start grows by that
factor per step. `values`: both sides send values (dyne's heat). `flux`: one side computes the flux through the cut and
sends it (dyne's waves). The last lines compare two points under the wave equation with the growth 1 + s D / 2 that follows for
small s by hand (docs/research/2027-01-01-late-values-stability.md). Needs numpy. Written by an AI assistant (Claude Code), 2027-01-01.
"""
import numpy as np


def radius(kind, n, s, late, ends=True):
    steps = 2 * late + 2
    a = np.zeros((n * steps, n * steps))
    cut = n // 2

    def at(point, age):
        return age * n + point
    for i in range(n):
        a[i, at(i, 0)] += 1 if kind == 'heat values' else 2
        if kind != 'heat values':
            a[i, at(i, 1)] -= 1
        for j in (i - 1, i + 1):
            if not 0 <= j < n:
                if ends:
                    a[i, at(i, 0)] -= s  # a fixed end is 0
                continue
            over = {i, j} == {cut - 1, cut}
            if over and kind == 'wave flux' and i == cut:
                # the owner's flux, late, made from its own value then and from this side's value as it was known then
                a[i, at(i, 2 * late)] -= s
                a[i, at(j, late)] += s
            else:
                a[i, at(i, 0)] -= s
                a[i, at(j, late if over else 0)] += s
    for age in range(1, steps):
        for i in range(n):
            a[at(i, age), at(i, age - 1)] = 1
    return max(abs(np.linalg.eigvals(a)))


if __name__ == '__main__':
    late = (0, 1, 2, 5)
    print('equation, form   s     ' + ' '.join(f'D = {d}  ' for d in late))
    for kind, sizes in (('heat values', (0.1, 0.5)), ('wave values', (0.01, 0.25, 0.9)), ('wave flux', (0.01, 0.25, 0.9))):
        for s in sizes:
            print(f'{kind:15s}  {s:<5} ' + ' '.join(f'{radius(kind, 16, s, d):.5f}' for d in late))
    print('two points, wave values, s = 0.001: ' + ', '.join(f'D = {d}: {radius("wave values", 2, 0.001, d, ends=False):.6f} (by hand {1 + 0.001 * d / 2:.6f})' for d in (1, 2, 5)))
