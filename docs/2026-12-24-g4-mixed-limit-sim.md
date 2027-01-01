# G4: the stability limit of mixed classical and learned chains, simulator against theory (2026-12-24)

> **Goal labels retired (2026-12-27, #567).** The goals G1 to G7 of #205 were retired; this work now belongs to stage 6 of the dyne-split rework (#561: mixing classical solvers with learned parts). The text below is unchanged.

- **Issue:** #520 (goal G4 of #205). Hypotheses G4-H1 to G4-H3 were written on #520 before the runs. The coordinator corrected them (20 000 steps, bisection to 0.001) before coding.
- Written by an AI assistant (Claude Code).

## The run

- dyne-sim, 65 points (h = 1/64), Dirichlet zero ends, α = 1, initial field sin(πx).
- `heat1d-actor` (classical) on the middle node; `heat1d-pinn-actor` (learned) on nodes 0 and 2.
- Point counts set exactly with `--weights`.
- r = α·dt/h².
- A run is **unstable** when max|u| at its last recorded step (step 18 000 of 20 000) exceeds 10× its initial maximum, or is not finite.
- The script is `theory/guarantee/mixed_limit_sim.py bisect`. Each run takes about 12–16 minutes on 4 cores, and the four bisections took about 2.5 hours.

## Result

| configuration | predicted r* (checker) | measured limit (bounded / unstable) | r_obs | r_obs − r* |
|---|---|---|---|---|
| L31 \| F3 \| L31 | 0.5399 | 0.5568 / 0.5575 | 0.5572 | +0.0172 |
| L30 \| F4 \| L31 | 0.5285 | 0.5421 / 0.5431 | 0.5426 | +0.0141 |
| L30 \| F5 \| L30 | 0.5214 | 0.5293 / 0.5302 | 0.5297 | +0.0083 |
| L28 \| F8 \| L29 | 0.5109 | 0.5127 / 0.5136 | 0.5132 | +0.0023 |

- **G4-H1 (bounded at r* − 0.01, unstable at r* + 0.01): refuted for k = 3 and k = 4, held for k = 5 and k = 8.**
  - Every lower end, r* − 0.01, was bounded; those runs were made directly.
  - k = 3 was run directly at r* + 0.01 = 0.5499: bounded over 20 000 steps.
  - For k = 4, 5 and 8 the upper end is read from the bisection, assuming one limit: k = 4's r* + 0.01 = 0.5385 lies below its bounded 0.5421, so it is bounded and H1 is refuted. k = 5's 0.5314 and k = 8's 0.5209 lie above their unstable points, so H1 holds.
  - The hypothesis is recorded as written.
- **G4-H2 (the predicted order k = 3 > 4 > 5 > 8): held.** Every pair is more than 0.001 apart.
- **G4-H3 (r_obs − r*, reported):** the measured limit is above the prediction in every configuration, by +0.017, +0.014, +0.008 and +0.002. The shift shrinks as the classical block grows.

## Is it the same problem? (checked before explaining the gap; #520, 2026-12-24)

These match between the checker and the run:
- the boundaries;
- the source (none);
- the definition of r;
- the block sizes;
- the interface exchange, which CI step 23 checks against the checker's map.

The learned update does not match. The checker assumes exact backward Euler, a linear map. The actor refits a small network u(x) each step: 5 Levenberg–Marquardt iterations, width 16, with the interface value as a soft penalty (λ_b = 1).

The update is not linear. Below the limit the field settles at a nonzero stationary state, a linear profile in each learned region with a jump at the classical points, instead of decaying to zero.

None of these settings moved k = 3's limit toward the prediction (L31 | F3 | L31, r = 0.55 and 0.545, 2000 steps, all bounded):
- 20 iterations;
- λ_b = 100;
- width 32 or 64;
- width 64 together with 20 iterations.

**The gap is not explained.** The leading candidate is that the learned step is not linear. A test of that, still to do, is the learned step's response to a small sharp perturbation at the interface, compared with backward Euler's.

## Is the learned step linear? (2026-12-25, #522)

The example `learned_linearity` (dyne-core, CI step 76) drives one learned region of the chain directly, L31 at
r = 0.55 with a fixed zero end and an interface. It compares the region's step with the checker's idealised step:
an explicit target at the interface end, exact backward Euler inside.

- **LIN-H1 refuted: the step is not homogeneous.** Its deviation from the idealised step is about 3e-6 in absolute
  size, whatever the field's amplitude: 4.9e-5, 7.4e-5, 3.0e-4 and 3.3e-3 relative, for amplitudes 1, 0.1, 0.01 and
  0.001. A fixed-size error like this gives a nonzero stationary state, as seen below the limit.
- **LIN-H2: the learned side smooths a sharp interface disturbance inward.** An interface value ε on a zero field:
  - moves the end point by g = 0.511–0.518 ε, where the idealised step gives 0.55 ε;
  - moves the next point by 0.33–0.41 ε, where the idealised step gives 0.156 ε.
- **LIN-H3: the step depends on its history.** The same state after a fresh start and after 20 warm steps gives next
  steps that differ by up to 1.3e-3. This figure is very sensitive to the last bits of the input field: with the
  host's `sin` instead of `libm::sin` for the starting field, it was 7.8e-3 on Linux (#524).
  The checker's one-step map is a function of the field alone, so it cannot
  describe this step exactly.

**Does this explain the gap? Partly, as a mechanism; not shown in numbers.** The unstable mode near the limit lives
on the classical points and their interfaces. A learned side that answers a sharp interface value with a smaller
end-point change, spread inward, damps that mode more than the idealised map does. So the limit should rise, as
measured, and more for a small classical block, also as measured. Putting the measured response into the checker,
to see whether it reproduces the measured limits, is not done.

**The same on every OS (2026-12-25, #524).** The first version of this harness built its starting field with the
host's `sin`, which differs in the last bit between operating systems, so its output differed between Linux, macOS
and Windows. It now uses `libm::sin`, and CI step 76 compares its exact output on all three.

## Does the measured interface response explain the gap? (2026-12-25, #526)

`theory/guarantee/measured_interface.py` builds the checker's one-step map with one change: the learned end point
next to the classical block takes `u + c·(explicit target − u)`. c = 1 is the checker's map. #522 measured
c = 0.5145 / 0.55 = 0.9355 (LIN-H2). CI step 78 runs it.

| k | checker r* (c = 1) | r* with the measured c | measured r_obs | residual with the measured c (prediction) | residual with c = 0.706 (a fit to these four limits, not a prediction) |
|---|---|---|---|---|---|
| 3 | 0.5399 | 0.5448 | 0.5572 | −0.0124 | +0.0020 |
| 4 | 0.5285 | 0.5314 | 0.5426 | −0.0112 | −0.0030 |
| 5 | 0.5214 | 0.5233 | 0.5297 | −0.0064 | −0.0014 |
| 8 | 0.5109 | 0.5116 | 0.5132 | −0.0016 | +0.0001 |

- **FIT-H0 held:** with c = 1 the script reproduces the checker's r* to 1e-4.
- **FIT-H1 held:** the measured c moves r* toward the measured limit for every k.
- **FIT-H2 (reported):**
  - **the predictive figure:** the measured c, 0.9355, closes about 28 % of the gap for k = 3, with an rms residual
    of 0.0090;
  - **a fit, not a prediction:** the single c that fits all four best is 0.706, with an rms residual of 0.0019. It
    is fitted to the same four limits, so it only shows that one parameter has the right shape.

**So the gap is explained partly.** A weaker interface response of the learned side has the right effect: one
damping parameter, fitted to them, reproduces all four limits within 0.003. But the damping it needs (c ≈ 0.71) is stronger than the
end point's measured response alone (0.94).

The rest has to come from what this one-parameter model leaves out:
- the inward spreading of the interface disturbance (LIN-H2's next point);
- the step's dependence on its history (LIN-H3);
- the response's dependence on r and on the field (#522 measured it at r = 0.55 on a zero field).

## Does the learned step's measured linearisation predict the limits? (2026-12-27, #555)

The question was whether measuring the learned step's whole response, rather than one end-point coefficient, predicts
the limits with no fitted parameter.

**The measurement.** The example `learned_jacobian` (dyne-core) drives `heat1d-pinn-actor` the way dyne-sim does for
the learned blocks of the four chains. For each block and each r = 0.50, 0.51, …, 0.58 it takes a fresh actor and
finite-differences one step around the zero field (central differences, ε = 1e-3). It records the change of every
point when one point of the block, the interface value or the interface gradient moves. The table takes about 12
minutes and is pinned in `theory/guarantee/learned_jacobian.txt`; CI step 89 recomputes one line and compares.

**The prediction.** `theory/guarantee/measured_jacobian.py` assembles each chain's one-step map from the measured
blocks, the classical block's exact explicit update and dyne-sim's interface coupling (the neighbour's edge value
and its one-sided gradient). Between the grid points it interpolates the blocks linearly in r and finds r* by
bisection.

- **MJ-H0 held: the assembly is right.** With the idealised learned block in place of the measured one, it gives
  the checker's r* to 1e-4 for every chain, from the r grid as well as at the exact r.
- **MJ-H1 refuted: the fresh-start linearisation predicts no limit.** Its chain map has a spectral radius above 1 at
  every r measured, 1.008 to 1.05 at r = 0.50, while the simulator is stable there. For k = 3 the left learned block
  alone has 1.02. The gradient columns are zero: this actor does not use the interface gradient.
- **MJ-H2: no residuals to report.**

**What this shows.** A learned step taken from a fresh start is not the operator of the running chain. The
simulator's learned actor carries its fitted network from one step to the next. That is the history dependence
LIN-H3 found (#522). It is also why the stationary state is nonzero and a fixed-size error appears (LIN-H1). A
prediction from measurements would have to linearise the warm actor along the chain's own trajectory, a time-varying
map, rather than one fresh step around zero. That is the next candidate, not done.

## Does the warm actor's linearisation along the trajectory predict the limits? (2026-12-27, #559)

The question was whether linearising the learned actors as they run, with their fitted networks carried from step to
step, predicts the limits where the fresh-start linearisation (#555) did not. The hypotheses were written on #559
before the runs.

**The measurement.** `dyne_core::actor::Actor` now keeps the instance's linear memory, with `memory_snapshot` and
`memory_restore`. A learned actor keeps its whole state (field and network) in linear memory, so a copy of it is a
complete snapshot. The example `learned_warm_jacobian` (dyne-core) runs each chain in-process as dyne-sim does, for
W = 2000 steps. It then snapshots the three actors and finite-differences one whole chain step (central,
ε = 1e-3) against each of the 65 points, restoring the snapshots before every evaluation. The result is the chain's
one-step map with the learned actors' history frozen at step W, a 65 × 65 matrix, at r = 0.50, 0.51, …, 0.58.
`theory/guarantee/warm_jacobian.py` reduces each matrix to its spectral radius, pinned in
`theory/guarantee/warm_jacobian.txt`. The 36 matrices took 10 minutes on 4 cores.

- **WJ-H0 held: the harness is right.** (a) A snapshot restored into a fresh instance continues bit-identically.
  (b) The in-process chain's field equals dyne-sim's bit for bit after 101 and after 2001 steps (L31 | F3 | L31,
  r = 0.55).
- **WJ-H1 refuted.** At r = 0.50, where every chain is stable, the radius is 0.9999, 1.0044, 1.0120 and 1.0199 for
  k = 3, 4, 5 and 8: below 1 for k = 3 only.
- **WJ-H2 refuted: no prediction.** In the stable range the radius stays between 0.996 and 1.022, with no trend in r.
  It crosses 1 at 0.5002 for k = 3 (r_obs 0.5572) and starts above 1 for the other three.
- **WJ-H3 (reported).** At step 2000 the field is not stationary. At r = 0.50, max|u| is about 0.090 and still falls
  by 1.1e-4 per step, the slow decay of the sin(πx) mode. Above the limit the field has diverged by step 2000
  (max|u| above 10, up to 1e191), so those matrices are not used. One case near the limit is odd and not explained:
  L30 | F4 | L31 at r = 0.54, below its r_obs of 0.5426, has max|u| = 3.45 at step 2000, while the 20 000-step
  bisection found r = 0.5421 bounded.

| chain | radius at r = 0.50 | 0.51 | 0.52 | 0.53 | 0.54 | 0.55 | 0.56 | r_obs |
|---|---|---|---|---|---|---|---|---|
| L31 \| F3 \| L31 | 0.9999 | 1.0032 | 1.0033 | 1.0035 | 1.0044 | 0.9970 | 0.9120 | 0.5572 |
| L30 \| F4 \| L31 | 1.0044 | 1.0091 | 0.9959 | 1.0144 | 1.0350 | diverged | diverged | 0.5426 |
| L30 \| F5 \| L30 | 1.0120 | 1.0220 | 1.0020 | 1.0000 | diverged | diverged | diverged | 0.5297 |
| L28 \| F8 \| L29 | 1.0199 | 1.0061 | diverged | diverged | diverged | diverged | diverged | 0.5132 |
| the slow mode's exact factor, 1 − 4r sin²(πh/2) | 0.9988 | 0.9988 | 0.9987 | 0.9987 | 0.9987 | 0.9987 | 0.9987 | |

**What this shows.** The dominant eigenvalue of the measured matrix is real or nearly so (an imaginary part of at most 0.01)
and close to 1. In the stable range that
is the slow sin(πx) mode, whose exact factor is 0.9987. The measured values scatter around it by up to 0.02, ten
times more than its distance from 1. So the measurement error decides whether the radius is above or below 1, and
this finite-difference linearisation cannot resolve a stability margin of 0.001. The error comes from the learned
step's refit: LIN-H1 (#522) found a fixed-size deviation of about 3e-6 per step; a central difference divides it by 2ε = 2e-3,
so it can reach about 1.5e-3 in each matrix entry. Holding the network fixed also leaves out the network's own evolution.

Two candidates follow, neither done:
- a measurement that does not difference one step: run two copies of the chain from snapshots that differ by a small
  interface-mode perturbation, and measure how fast they separate over many steps (a finite-time growth rate);
- the same linearisation on the interface mode alone, projected out of the slow mode, with a larger ε.

## What CI checks

CI step 75 runs `mixed_limit_sim.py bracket` on L31 | F3 | L31 for 2000 steps. It must be bounded at r = 0.55 and unstable at r = 0.58: the bracket the simulator shows, not the predicted one. A change to the learned actor that moves this bracket fails CI.

CI step 105 (#559) checks the warm linearisation's harness (WJ-H0a; WJ-H0b after 101 steps). It recomputes one line,
L31 | F3 | L31 at r = 0.55 after 2000 steps, which must equal `theory/guarantee/warm_jacobian_line.txt`. It also
requires the pinned result: WJ-H1 and WJ-H2 refuted.

## Limits

- One instability test (10× growth by step 18 000).
- One initial field.
- One learned-solver setting for the table.
- 65 points.
- The bisection assumes a single limit between its ends.

## Raw output of the recorded run

The k = 8 bisection was restarted once: the first attempt stopped when dyne-sim exited with a nonzero status on a diverged run, and the script now accepts that exit status.

```
L31 | F3 | L31, 20000 steps, predicted r* = 0.5399
  r = 0.5299: bounded (0.999 -> 0.000305)
  r = 0.5700: unstable (0.999 -> 3.86e+154)
  r = 0.5500: bounded (0.999 -> 0.00136)
  r = 0.5600: unstable (0.999 -> 3.38e+93)
  r = 0.5550: bounded (0.999 -> 0.231)
  r = 0.5575: unstable (0.999 -> 2.39e+83)
  r = 0.5562: bounded (0.999 -> 0.466)
  r = 0.5568: bounded (0.999 -> 0.545)
  limit between 0.5568 (bounded) and 0.5575 (unstable); r_obs = 0.5572, r_obs - r* = +0.0172
L30 | F4 | L31, 20000 steps, predicted r* = 0.5285
  r = 0.5185: bounded (0.999 -> 0.000193)
  r = 0.5500: unstable (0.999 -> 7.08e+154)
  r = 0.5343: bounded (0.999 -> 0.00947)
  r = 0.5421: bounded (0.999 -> 0.451)
  r = 0.5461: unstable (0.999 -> 8.59e+45)
  r = 0.5441: unstable (0.999 -> 1.14e+22)
  r = 0.5431: unstable (0.999 -> 8.97e+17)
  limit between 0.5421 (bounded) and 0.5431 (unstable); r_obs = 0.5426, r_obs - r* = +0.0141
L30 | F5 | L30, 20000 steps, predicted r* = 0.5214
  r = 0.5114: bounded (0.999 -> 0.000207)
  r = 0.5400: unstable (0.999 -> 6.39e+199)
  r = 0.5257: bounded (0.999 -> 0.00956)
  r = 0.5329: unstable (0.999 -> 2.42e+85)
  r = 0.5293: bounded (0.999 -> 0.485)
  r = 0.5311: unstable (0.999 -> 1.96e+11)
  r = 0.5302: unstable (0.999 -> 3.59e+88)
  limit between 0.5293 (bounded) and 0.5302 (unstable); r_obs = 0.5297, r_obs - r* = +0.0083
L28 | F8 | L29, 20000 steps, predicted r* = 0.5109
  r = 0.5009: bounded (0.999 -> 1e-06)
  r = 0.5300: unstable (0.999 -> inf)
  r = 0.5154: unstable (0.999 -> 3.44e+40)
  r = 0.5082: bounded (0.999 -> 3.42e-08)
  r = 0.5118: bounded (0.999 -> 2.32e-07)
  r = 0.5136: unstable (0.999 -> 3.6e+04)
  r = 0.5127: bounded (0.999 -> 7.84e-05)
  limit between 0.5127 (bounded) and 0.5136 (unstable); r_obs = 0.5132, r_obs - r* = +0.0023
```
