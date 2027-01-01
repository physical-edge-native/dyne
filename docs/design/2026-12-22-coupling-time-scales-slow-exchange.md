# Coupling strength, time scales and a slower exchange in the split decision

> **Goal labels retired (2026-12-27, #567).** The goals G1 to G7 of #205 were retired; this work now belongs to stage 3 of the dyne-split rework (#561: global components and local time steps). The text below is unchanged.

- Date: 2026-12-22
- Issue: #486, steps 4 (physics in the split decision) and 6 (slow parts exchanged every few steps). Context: #473
  (sharing with a central machine, the coarse problem, step 5), G1 (#487)
- Status: design, written **before building**. The method is level 0 and the hypotheses' thresholds are level 1, for
  the coordinator's review; the maintainer can overrule. It answers the coordinator's note on #486: conservation under
  delay is a gap today.
- Written by an AI assistant (Claude Code).

## Question

A split that follows the physics should know three things:
- how strongly two parts of the problem are coupled, for example a wall or a change of conductivity;
- on what time scale a change on one side matters on the other;
- whether that allows exchanging some values less often, without breaking what Dyne guarantees.

Today the split decision knows only bytes per value and, since #493 and #501, where the devices are.

## 1. Coupling strength: what it changes

Take heat with a conductivity per face. The explicit step of cell i is
`u_i' = u_i + Σ_j r_ij (u_j − u_i)`, with `r_ij = k_ij Δt / h²` on the face between cells i and j.

- **A coupling of exactly zero** (an insulating wall, `r_ij = 0`): cell i does not read cell j. The value need not be
  sent, so a cut along such a wall costs no bytes. This is the same as solid cells in the airflow, which are never sent
  (`dyne_native::flow3d_parts`, #494).
- **A small but nonzero coupling** (a thin wall): the bits still depend on the neighbour's value every step. Under
  Dyne's default guarantee (split = single, bit for bit) the bytes stay the same. Weak coupling changes nothing in the
  default run. What it changes is the **time scale**: a change in u_j moves u_i by about `r_ij · Δu` per step, so the
  e-folding time of the influence across the face is about `1 / r_ij` steps.

**Decision (level 0):**
- `dyne_split::Problem` gets an optional **coupling per input**, parallel to `inputs`. The default is none, which
  leaves every existing problem unchanged.
- An input whose coupling is exactly zero is dropped from the problem graph, so it costs no bytes.
- Partitioners keep using bytes as edge weights in the default, bit-exact mode. The coupling is read only by the
  slower exchange (section 3) and by the new measures (section 4).

## 2. Time scales

- **Stability.** The explicit heat step is stable for `Σ_j r_ij ≤ 1/2` per cell (1/4 for each of four equal faces in
  2D). For the airflow, the BGK relaxation time is τ > 0.5 with a low lattice speed (design record of G1). The split
  never changes these: every cell computes the same operations.
- **The delay a coupling allows.** If the value across face ij is up to `k − 1` steps old, the error it adds to u_i per
  step is at most `r_ij · max|u_j(n) − u_j(n − m)|` for m < k. Over k steps that is about `k · r_ij · |∂u_j/∂t| · k`.
  This is a bound to be checked by measurement (CT-H3), not a proven result.

## 3. A slower exchange, and conservation

**The option.** Values across cut faces whose coupling is below a threshold are exchanged once every k steps; all
others every step. It is **off by default**, and with it off, every run stays bit-exact against the single run.

**Two checks when it is on:**
1. **Bit-exact against the single run with the same schedule.** The single run uses the same k-step-old values on the
   same faces. This keeps a bit-for-bit check for the option itself.
2. **The error against the every-step run**, reported against the bound of section 2.

**Conservation (the gap the coordinator named).** With stale values, the two sides of a face can compute different
fluxes. Side i uses `r (u_j^old − u_i)` and side j uses `r (u_i^old − u_j)`. They no longer cancel, so the total heat
drifts. The proposal is a **conservative stale exchange**:
- for every slow face, both sides compute the face's flux from **the same pair of values**, the snapshot exchanged at
  the last exchange step, and hold it for the k steps;
- side i adds `+F_ij` and side j adds `−F_ij`, where `F_ij` is one f64 computed identically on both sides from the same
  operands;
- the two contributions are then exact negatives, so the total heat changes only by rounding in the sums, not by the
  delay.

This is the finite-volume idea of one flux per face, used in conservative coupling of solvers. The design states it as
the condition under which a claim about invariants can be made. Without it, no claim about conservation is made.

## 4. Measures, added to the measures record

For each split:
- **bytes across zero-coupling faces**: expected 0;
- **the smallest coupling cut** and its time scale `1 / r`;
- **with the slower exchange**:
  - bytes per step, against the every-step run;
  - the largest error against the every-step run;
  - the drift of the total heat over the run, relative.

## 5. Hypotheses (stated before building)

- **CT-H1:** a split whose cuts lie on zero-coupling walls sends no bytes across them, while a split through the
  coupled interior does. This holds by construction; it is shown, not claimed as a finding.
- **CT-H2:** with the conservative stale exchange (k = 4, 8), the total heat's relative drift over 1000 steps is below
  1e-12 (rounding). With the naive stale exchange it is larger than that.
- **CT-H3:** at the same k, the error against the every-step run is smaller when the slow faces are weak couplings
  (r ≤ 0.01) than when they are strong ones (r = 0.2), and it stays within the bound of section 2.

### Change of 2026-12-22, after step 3 (PR #510), decided by the coordinator on #486

Step 3's results refuted CT-H2 and CT-H3, and they stay recorded as refuted.
- **CT-H2:** the conservative exchange kept the total heat to about 5e-16 where it was stable. But with a strong wall
  (r = 0.2) at k = 8 it diverged.
- **CT-H3:** in the conservative mode at k = 4, the weak wall erred more (6.7e-6) than the strong one (1.3e-6).
- **The reason:** holding a face's value or flux for k steps acts like an explicit step k times longer on that face,
  so stability needs roughly `k · r ≤ 1/2`.

**The rule from now on:**
- Each slow face gets its own `k_f = min(k, ⌊1 / (2 r_f)⌋)`, at least 1, where k is the requested exchange interval.
- A uniform k given explicitly is refused when any slow face has `k · r > 1/2`, and the refusal names the face.
- The default stays every step, and bit-exact.

**CT-H4, stated before running the rule:** with the per-face k and requested k = 4 and 8, on both the weak (r = 0.01)
and the strong (r = 0.2) wall:
- every run stays finite and bounded;
- the conservative mode keeps the total heat's relative drift below 1e-12;
- every run's largest error against the every-step run is within its bound estimate;
- every split run equals its same-schedule single run, bit for bit.

## 6. Pass conditions

1. The default stays bit-exact. Existing CI steps keep their pinned outputs.
2. With the slower exchange, split equals single with the same schedule, bit for bit.
3. The conservative scheme's drift and both schemes' errors are measured and pinned by a CI step. CT-H1 to CT-H3 are
   reported as held or refuted.

## 7. Plan (small PRs)

1. Coupling per input in `dyne_split::Problem`; zero couplings are dropped (CT-H1).
2. A 2D heat solver with face conductivities in `dyne-native`, with a fixed operation order, split = single.
3. The slower exchange, naive and conservative, with the same-schedule check (CT-H2, CT-H3).
4. The measures, added to `docs/design/2026-12-18-structure-aware-split-measures.md`.

## Alternatives considered

- **Weighting partitioners by coupling in the default mode.** In the default mode the bytes do not depend on
  coupling, except at zero. Weighting cuts by coupling there would optimise something the default run does not pay
  for. It is kept for the slower exchange.
- **Making the slower exchange the default.** That would give up bit-exactness against the single run, which is Dyne's
  central check. Rejected.
