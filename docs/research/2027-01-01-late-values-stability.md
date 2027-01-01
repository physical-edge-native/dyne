# Values that come late or not at all: when a realtime run stays bounded

Issue #642. Written by an AI assistant (Claude Code), 2027-01-01.

In the realtime mode no device waits. Each goes on with the last values that arrived. A time step that is stable with the
newest values can grow without bound with old ones. This note says for which of Dyne's problems that cannot happen, for
which it does, and what is open. Dyne's plan calls a realtime split `verified` only for the first kind.

## Answer

| Problem in Dyne | With late or lost values | Plan |
|---|---|---|
| Heat conduction (explicit), values exchanged, floating point | bounded for every delay and every loss (proof below) | `verified` |
| Transport by a constant flow (upwind), the same conditions | the same | `verified` |
| Heat or transport next to a global model that balances what was lost (`--convert-mode solvers`) | the corrections add to the field, and a run **does** leave the range of its first values (`a_plan_with_the_balancing_model_does_not_claim_what_holds_without_it` in `crates/dyne-split/tests/flux_balance.rs`); whether it can grow without bound is open | `unverified` |
| Waves, vibration (no damping) | **grows with one step of constant delay**, however small the time step (below) | `unverified` |
| Poisson, solved by iteration, fixed edges | the sweeps converge if every border value is replaced again and again; the corrections of the global component are not covered by that theorem | `unverified` |
| Heat or transport with a part in fixed point | not shown: each step rounds to a fixed grid, which can add up | `unverified` |
| Heat with small steps in some places (`local_time_steps`) | not shown | `unverified` |
| Lattice Boltzmann | open: the collision is not linear, and already in time the condition on `tau` is only necessary | `unverified` |
| Converted models with the coefficients of heat, diffusion along axes or transport | bounded for every delay and every loss | `verified` (#669) |
| Converted models trained under `--max-influence` | a contraction: bounded, and the run forgets its first values | `verified` (#669) |
| Converted models trained without it | nothing shown for any of the seven tried | `unverified` |
| Robot controllers | open: the body is in the loop and its gain is not known | `unverified` |

**Bounded is not accurate.** The result says that no value leaves the range of the first ones. It does not say that the run stays
near the run on one device. Asynchronous heat schemes keep their stability and lose accuracy [1, 2], and Dyne's own example
in the guide differs by about 2 % with every message one step late.

## The proof for heat and transport

The new value of unit `i` is

```text
u_i(k+1) = (1 - w_i) u_i(k) + sum over neighbours j of w_ij u_j(s_ij(k)),     w_i = sum of w_ij,  w_ij >= 0,  s_ij(k) <= k
```

Its own value is the newest one. `s_ij(k)` is the step of the value of `j` that is in use, which may be any earlier one. Let
`M(k)` be the largest magnitude of all values up to step `k`, the first ones included. If `w_i <= 1`, all weights are at least
0 and add up to 1, so `|u_i(k+1)| <= M(k)`, and therefore `M(k+1) = M(k)`. The same holds for the largest and the smallest
value, with 0 included where an edge is fixed at 0. Nothing was used about `s_ij(k)` except that the value existed: **it may be late
by any number of steps, arrive out of order, or never arrive.** The condition is also needed for this argument: with `w_i > 1`
the weight `1 - w_i` is negative.

This is not new. For the heat equation in one dimension, [1] writes the scheme with random delays as a switched system and notes
that the maximum norm of every mode is 1. It calls the result marginal stability.

**What it means for Dyne's numbers.**

- Heat in `d` dimensions: `w_ij` is `alpha dt / dx²` on a face, and there are at most `2 d` faces. A face between two
  places has the harmonic mean of their `alpha`, which is at most the larger one. So `w_i <= 2 d · max(alpha dt / dx²)`, which
  the known condition `alpha dt / dx² <= 1 / (2 d)` makes at most 1. Walls take faces away and make `w_i` smaller.
- Upwind transport: one neighbour per axis with `u_a dt / dx`, so `w_i` is their sum.

**Conditions of the implementation, all checked.** The parts send *values*, and each side computes with its own newest value.
If one side computed the flux and sent it, the other side's own value in it would be old, the weights could be negative,
and the run does grow (`late_values_of_heat_never_grow` in `crates/dyne-split/tests/realtime_run.rs` records the case). Nothing else acts on the field: no global
component, no flow that changes by a schedule.

**Rounding.** The proof is for exact arithmetic. In floating point, with the unit roundoff `e` (`2^-24` for f32, `2^-53` for f64), one step can add at most
about `(4 d + 5) e M` to first order: the rounded differences, products, sums and the rounded coefficient. In the worst case in f32 and
three dimensions that is a factor of about 1.000001 per step. The bound then is useful for up to some 100,000 steps; in f64
rounding does not matter in practice.

## Why waves grow

The wave equation's step is `u(k+1) = 2 u(k) - u(k-1) + s · (differences to the neighbours)`. The weights 2 and -1 add up to 3 in magnitude, so the
argument above does not apply. That alone would show nothing. But two points with a late value between them already grow. For their
difference `v`

```text
v(k+1) - 2 v(k) + v(k-1) = - s (v(k) + v(k-D))
```

Without delay `v ~ z^k` with `z = e^(i t)`, `t² = 2 s` for small `s`. A delay `D` multiplies the second term by `e^(-i D t)`. Its
imaginary part acts like a negative friction, and to first order `|z| = 1 + s D / 2 > 1` for every `D >= 1`. A smaller time step
makes the growth slower and does not stop it.

`theory/guarantee/late_values.py` computes the growth per step for a chain of 16 points cut in the middle, with every
message `D` steps late (`s` is `alpha dt / dx²` or `(c dt / dx)²`):

| Equation | `s` | `D = 0` | `D = 1` | `D = 2` | `D = 5` |
|---|---|---|---|---|---|
| heat, values | 0.5 (the limit) | 0.98297 | 0.98481 | 0.98634 | 0.98964 |
| waves, values | 0.01 | 1.00000 | 1.00113 | 1.00248 | 1.00605 |
| waves, values | 0.9 | 1.00000 | 1.10843 | 1.09930 | 1.07403 |
| waves, flux (as in Dyne) | 0.25 | 1.00000 | 1.04401 | 1.04742 | 1.03207 |

For two points and `s = 0.001` it gives 1.000500 for `D = 1`, as by hand. Others saw the same kind of thing: with late values at the
borders, a simulation of an acoustic wave became unstable, the sooner the longer the delay [3].

This shows growth for these chains and a *constant* delay. It is no theorem about every wave problem, so the plan says
`unverified` and not "unstable". The record could only say "violated" after working out the growth for the split and the delay at hand. Damping
could help. Dyne's built-in wave and vibration have none, so it was not examined.

## What the literature gives beyond this

- **Contractions in the maximum norm converge.** If a map has a fixed point and brings every point closer to it by a factor `c < 1` in a
  weighted maximum norm, its asynchronous iteration converges to it, if every component is updated and every old value is
  replaced again and again. With delays of at most `D` and updates at least every `B + 1` steps, the error shrinks at least like
  `c^(k / (B + D + 1))` ([4], theorems 4.27 and 4.28). The authors credit Bertsekas and Tsitsiklis.
  For a linear step with matrix `A` this is the condition `rho(|A|) < 1`, which goes back to Chazan and Miranker. [5] cites it as sufficient.
- **Linear systems with nonnegative weights are insensitive to delays**: such a system is stable for all delays of a wide class if and
  only if it is stable without delay ([6], corollary 6).
- **Weights that add up to exactly 1** are the border case: bounded, as above, but convergence needs more (heat with insulated
  edges keeps a total, and late values change that total).

**Poisson.** Dyne's sweep for fixed edges has `rho(|A|) < 1`, so the sweeps alone fall under [4]. The realtime solve also
adds corrections of the global component. Dyne limits how often that can happen, and the argument for that is in
`crates/dyne-split/src/global_realtime.rs`. It was not checked again here, so the plan does not claim it. The run itself says at its
end whether the residual is small enough.

**Converted and trained models.** In the synchronous mode Dyne verifies a model that reads its own output if the product of its layers' spectral
norms is below 1. That is a contraction in the *Euclidean* norm, and the theorem above needs the *maximum* norm over the parts. So
this record must not be carried over to the realtime mode, and Dyne does not do that. A condition that would do: bound the gain from every part
`j` to every part `i`, put the bounds into a matrix `G`, and check `rho(G) < 1`. A robot controller also has the body in its loop, whose
gain Dyne does not know. For that case nothing follows.

## Converted models (issue #669)

A converted model has small models on places and one global model. In the real-time mode a part uses its own newest values, and
values, summaries and corrections of other steps.

**The statement.** Let `A` bound every influence, entry by entry: for any two sets of values, whichever steps they come from,
`|new_i - new_i'| <= sum_j A_ij |u_j - u_j'|`. A value's influence on itself is in `A`, and so are the ways through the global model: a summary is
a mean over a part at one earlier step, and a correction is a function of summaries. Let `v > 0` with `A v <= q v`, and let `M` be
the largest `|u_i| / v_i` of all steps so far.

1. `q <= 1`, and the model gives 0 where all values are 0: then `|new_i| <= q v_i M`, so `M` never grows. Nothing was used about the steps the
   values are from, so this holds **for every delay and every loss, also for a message that never comes**.
2. `q < 1`, and the model gives at most `c v_i` where all values are 0: then `M` stays below `max(M at the start, c / (1 - q))`, again for every delay and
   every loss. For two runs with the same delays and losses, the largest difference among the values in use shrinks by `q` each time all
   of them were replaced. So **if old values are replaced again and again**, the two come together. With losses for ever they need not.

The plan says `verified` for these two and for nothing else. That a network ending in `tanh` and a linear layer cannot give more than some
largest number is true for every input. It is named in the plan, and does not make it `verified`: it was 6 to 8 where the
values were around 1.

**How `A` is found** (`dyne_split::sn::late`). Linear weights: their magnitudes. Networks: the slope of `tanh` is between 0 and 1, and an interval is
carried over all ways through the network. All bounds are rounded up. `v` comes from applying `A` again and again; any `v` gives a true bound. Rounding
of the run itself is not covered, as above.

**The pass conditions** were written in the issue before any measurement: no run goes beyond a stated bound; waves are not `verified`; a changed
plan is refused. All three hold.

**Results.** Places 16 x 12 (vibration: 20), 4 parts, `dt` at which heat has `alpha dt / dx²` of 0.05 or 0.25 (the limit). "Worst" is the largest value of any run over the
largest first value: every message 0, 1, 2, 5 or 9 steps late, none, 30 % or 90 % lost, five kinds of first values, 300 steps
(`cargo run --release -p dyne-split --example late_bounds`). Trained: 2000 steps, 64 samples.

| Problem | Own coefficients: `q`, worst | Trained freely: accuracy, `q`, worst | Trained with `--max-influence 0.99`: accuracy, `q`, worst |
|---|---|---|---|
| heat 0.05, insulated | 1, 1.00 **verified** | 0.995, 21, 2.7 | 0.966, 0.987, 0.99 **verified** |
| heat 0.25, insulated | 1, 1.00 **verified** | 0.943, 20, 1.6 | 0.744, 0.968, 0.99 **verified** |
| heat 0.25, fixed edges | 0.977, 1.00 **verified** | 0.974, 19, 1.0 | 0.987, 0.966, 0.99 **verified** |
| diffusion along axes | 1, 1.00 **verified** | 0.989, 19, 1.2 | 0.747, 0.955, 0.89 **verified** |
| transport | 1, 1.00 **verified** | 0.948, 23, 2.4 | 0.572, 0.982, 0.99 **verified** |
| fourth-order | 1.23, 1.2 | 0.955, 59, 1.1 | 0.803, 0.934, 0.94 **verified** |
| wave | 2.41, 4.6e7 | 0.994, 34, 7.2 | 0.482, 0.989, 1.05 **verified** |
| vibration | 2.41, 3.7e4 | not tried | not tried |

- **For models trained freely the answer is none of seven.** The bound is 19 to 59 where at most 1 is needed, while no run went beyond 7.2
  times its first values. So the bound is far too coarse for them, and it does not say that they are unstable.
- **The limit costs accuracy, from nothing to half of it.** It costs little where every place needs nearly the same rule (weak coupling, fixed edges). At an insulated
  edge a place keeps more of its own value than an inner one, and transport depends on the direction. A shared network does both by
  ways that cancel each other, which no bound of this kind can use. A wave's step has influences that add up to 3, so a model under
  the limit cannot be one.
- The wave model under the limit is stable and wrong: **`verified` says nothing about accuracy.**

**After many steps.** The distance to the solver's run, relative to its size (1 is as far as giving zero), all messages in time:

| Problem | 20 steps: free, limited | 100 steps: free, limited |
|---|---:|---:|
| heat 0.05, insulated | 0.09, 0.14 | 0.43, 0.29 |
| heat 0.25, insulated | 1.9, 0.19 | 5.9, 0.67 |
| heat 0.25, fixed edges | 1.3, 0.09 | 13, 0.47 |
| diffusion along axes | 0.11, 0.92 | 0.71, 1.04 |
| transport | 1.1, 1.1 | 7.4, 0.31 |
| fourth-order | 0.78, 0.82 | 1.1, 1.0 |
| wave | 1.1, 1.0 | 23, 1.0 |

The limited models are nearer in 9 of 14 cases, because the free ones drift away. Values near 1 mean that the limited model has forgotten the solution:
a contraction always does, in time. Neither kind replaces the solver here; its own coefficients need no training and are `verified`.

**Not covered:** more than one round of exchange in a step, values without a place, airflow, and every model that is used once per input (it feeds
nothing back). Only heat-like problems on one small grid were tried, with simulated messages.

## What was read, and what was not

| | Source | Read |
|---|---|---|
| 1 | Lee, Bhattacharya, Gupta, *A switched dynamical system framework for analysis of massively parallel asynchronous numerical algorithms*, [arXiv 1503.03952](https://arxiv.org/abs/1503.03952) | sections II to IV |
| 2 | Aditya, Donzis, *High-order asynchrony-tolerant finite difference schemes for partial differential equations*, [arXiv 1702.00496](https://arxiv.org/abs/1702.00496) | abstract, introduction; the rest was searched for "stability" |
| 3 | *Evaluation of finite difference based asynchronous partial differential equations solver for reacting flows*, [arXiv 2204.01133](https://arxiv.org/abs/2204.01133) | the passage on the acoustic wave (figure 4); the rest was searched |
| 4 | Feyzmahdavian, Johansson, *Asynchronous iterations in optimization: new sequence results and sharper algorithmic guarantees*, [arXiv 2109.04522](https://arxiv.org/abs/2109.04522) | section 4.4; not the appendix with the proofs |
| 5 | Vogl, Atkins, Fox, Międlar, Ponce, *Modifying the asynchronous Jacobi method for data corruption resilience*, [arXiv 2206.08479](https://arxiv.org/abs/2206.08479) | the passage on Chazan and Miranker |
| 6 | Feyzmahdavian, Charalambous, Johansson, *Asymptotic stability and decay rates of homogeneous positive systems with bounded and unbounded delays*, [arXiv 1406.7210](https://arxiv.org/abs/1406.7210) | the theorems' statements; not the proofs |

**Still to be read** (this environment's network did not reach them): Chazan and Miranker, *Chaotic relaxation* (1969); Baudet,
*Asynchronous iterative methods for multiprocessors* (1978); Bertsekas and Tsitsiklis, *Parallel and distributed computation* (1989),
and their papers on partially asynchronous iterations. What is said of them here comes from [4] and [5]. Whether
`rho(|A|) < 1` is also *necessary* is often stated; no proof of it was read, and nothing here uses it. The proof for heat and transport does not
depend on any of these sources.
