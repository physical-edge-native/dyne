# G4: classical and learned regions mixed, the bound and the choice (2026-12-24)

> **Goal labels retired (2026-12-27, #567).** The goals G1 to G7 of #205 were retired; this work now belongs to stage 6 of the dyne-split rework (#561: mixing classical solvers with learned parts). The text below is unchanged.

- **Issue:** #474 (solver per region in the split decision), step 2; goal G4 of #205 (theory of the guarantee).
- **Decided:** hypotheses MX-H1 to MX-H3 written on #474 before coding (2026-12-24). The limit below was decided by
  the coordinator on 2026-12-23 (#474, option (c)). The maintainer can overrule both.
- Written by an AI assistant (Claude Code).

## What was run

2D heat on 34 × 34 cells with zero borders, r = 0.2, 20 steps, split into 2 × 2 and 4 × 4 regions. Each region uses
either Dyne's explicit stencil or G7's trained stencil (5 → 8 tanh → 1, #506). Code: `dyne_native::mixed2d`.
Example: `mixed_solver_2d` (CI step 74).

## Results

- **MX-H1 held.** The mixed run stays within the sum of its measured one-step defects of the classical run, at every
  step, for every assignment tried: none learned, all learned, each single region learned, and a checkerboard. The
  bound needs r ≤ 1/4, so that the classical map has ‖Φ‖∞ ≤ 1.
- **MX-H2 held.** The split mixed run equals the one-machine mixed run bit for bit, for 2 × 2 and 4 × 4 regions.
- **MX-H3 held (reported).** The per-region test, with each region's defect measured while it alone is learned,
  allowed only assignments whose measured bound stayed below the target. With 2 × 2 regions, 3 of 4 were allowed:
  0.451 against 1.136. With 4 × 4 regions, 9 of 16: 0.355 against 0.753.
- **Reported:** G7's stencil is a poor solver here. With all regions learned, the error after 20 steps is 0.19.

## Limit for 2027-02-21: the cost model never prefers the learned stencil at one step size

At one shared step size, the cost model never chooses the learned stencil, because it costs more operations:

| Solver | Operations per cell and step |
|---|---|
| G7's learned stencil | about 100 (40 multiply-adds, 8 `tanh`, 8 output multiply-adds) |
| classical stencil | 6 |

The theory keeps one step size for a mixed split, limited by the classical points (r ≤ 1/4 in 2D). So a learned
region buys no longer step either. The 1D example (`split_solver_choice`, CI step 63) shows the same: the learned
solver is allowed under a loose target but never chosen.

This is a loss for the learned solver in this setting, recorded as it is. The choice between the classical and the
learned solver stays with the accuracy check and the device refusals. G4's pass conditions do not change: MX-H1 to
MX-H3 are about the bound and identical bits, not about the learned solver winning on cost.

## After 2027-02-21 (candidates, not planned)

- **(a)** All regions learned with a step longer than the classical limit. This needs a learned solver that is
  valid at that step, such as the 1D backward-Euler network (`heat1d-pinn-actor`). G7's explicit stencil is not one.
- **(b)** Regions with no classical model (unknown physics), where the learned solver is needed rather than chosen.

## Alternatives considered

- Counting a learned solver as cheaper on a GPU-class device. Rejected: at one step size the classical update is
  cheaper on the same device too, so the device changes nothing in the comparison.
