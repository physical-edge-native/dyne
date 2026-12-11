# Stability of mixed classical and learned solvers: what Dyne proves, and what PhysicsNeMo and preCICE provide (issue #312)

*Research notes, 2026-12-11. Written by an AI assistant (Claude Code, the scheduled night run) for the effect study set
by the maintainer's decisions of 2026-12-11 (pena-meta `decisions/2026-12-11-dyne-as-partitioning-library.md`).
Sources were read through web search on 2026-12-11; what was not confirmed in the source is marked.*

## The question

When part of a split problem is computed by a learned model and the rest by a classical solver, does the whole stay
stable, and how accurate is it? Do existing tools (NVIDIA PhysicsNeMo, preCICE) have a mechanism that guarantees
this?

## 1. What Dyne already proves (in the repository)

`theory/guarantee/residual_bound.py` (#159, #197; the slide figure is in #306) states and checks this:

- **Assumption.** The ideal one-step map Φ of the whole chain has norm at most 1 in the maximum norm. Φ is classical
  points explicit, learned interiors solved exactly by backward Euler. This is proven for the explicit heat equation
  with r ≤ 1/(2d): 1/2 in 1D, 1/4 in 2D, 1/6 in 3D, including nudging with 0 ≤ γ ≤ 2.
- **Statement.** If the learned regions leave a one-step defect ρ_k, then ‖u_n − v_n‖ ≤ ‖u_0 − v_0‖ + Σ_k ‖ρ_k‖. The
  bound grows at most linearly and cannot be improved in general: a constant defect reaches it.
- **Link to training.** Inside a learned region the defect is at most the largest deviation at the region's ends plus
  the backward-Euler residual of what the network computed, because ‖B⁻¹‖ ≤ 1.
- **Checked:**
  - in CI, on synthetic defects in 1D, 2D and 3D;
  - in dyne-sim, with the learned solver on one device, on four devices, and mixed with classical devices;
  - in the sharpness case, where just above the limit on r, ‖Φ‖ > 1.

Two properties make this useful for splitting:

- **It is a posteriori and local.** Each device can measure its own defect at every step (its values against the
  exact step from the same previous values). The sum is a certificate computed during the run, not a promise made at
  training time.
- **It holds for any split.** The norm argument does not depend on where the borders are, which matches Dyne's
  bit-exact splitting.

**Its limits:**

- **Contractive schemes only.** It needs a scheme whose one-step map does not grow in the chosen norm. The explicit
  heat equation qualifies.
- **Not the wave equation as stated.** Dyne's wave scheme is not contractive in the maximum norm. Its natural norm is
  a discrete energy, which a centred scheme under its stability limit conserves rather than reduces. A wave version
  needs the same argument in that energy norm. That is plausible, but neither written nor checked.
- **Nonlinear problems:** not covered.
- **Accuracy:** the bound says how far the mixed run is from the classical one, not from the physical truth.

## 2. NVIDIA PhysicsNeMo

- **What it is.** A framework for training physics-informed networks and neural operators; it is not a coupling
  layer.
- **No mechanism found.** No stability guarantee or check for a network coupled to a numerical solver turned up in
  the documentation or in the work that uses it.
- **The closest work is empirical.** A hybrid of a Fourier neural operator trained with PhysicsNeMo and a lattice
  Boltzmann solver ([arXiv 2604.27158][fnolbm], described in [NVIDIA's blog][nvblog]): the operator alone diverged
  under autoregressive rollout, while the hybrid with periodic solver corrections stayed stable. The authors
  attribute this to the corrections and give no proof.
- **The research list** ([physicsnemo docs/research.rst][pnres]) mentions coupling Modulus networks (PhysicsNeMo's
  predecessor) with conventional solvers through preCICE, without stability results.

**Conclusion:** no guarantee; stability is observed case by case.

## 3. preCICE

**What it is.** A coupling library for partitioned multi-physics.

**What it does for stability:**
- **Implicit coupling.** Each time step is iterated until the coupling data converge, with checkpoints so that time
  only advances once they do. preCICE presents this as what stabilises strongly coupled problems
  ([preCICE, implicit coupling][impl]).
- **Acceleration.** Quasi-Newton methods (IQN-ILS, IQN-IMVJ) or relaxation ([acceleration configuration][accel]).
- **Conditions.** The documentation states that each participant must itself converge properly, ideally with an
  inner tolerance about two orders of magnitude tighter than the coupling's. It also warns that too large initial
  relaxation can cause instability.
- **Known instability.** The preCICE v2 paper notes that combining several pairwise implicit schemes has been shown
  to be unstable ([preCICE v2][v2]).

**What it does not do:**
- **No guarantee about the participants.** It makes the coupling consistent; it does not prove a learned participant
  stable or bound its error. If a surrogate drifts, implicit coupling converges to the drifted state.
- **No ML-specific mechanism.** There is an official tutorial coupling a neural-network surrogate for the 1D Burgers
  equation ([tutorial][burgers]), and student theses couple PINNs and CNNs ([TUM theses][tum1]). None of them adds a
  stability mechanism for the learned side.
- **Conservative mapping** between non-matching meshes is offered. Whether it guarantees conservation of energy in
  coupled ML cases was not confirmed in the sources read.

**Conclusion:** a convergence mechanism for the coupling iteration, under conditions it cannot check; no guarantee
for learned participants.

## 4. The wider literature

- **Direct corrections have no formal guarantee.** Learned corrections added to a coarse solver's output can amplify
  errors over long rollouts. The authors of INC ([Wei et al., arXiv 2511.12764][inc]) state that such methods "still
  provide no formal stability guarantee".
- **INC itself** moves the correction inside the governing equations and reports a theory of improved long-term
  stability, with large empirical gains. The exact assumptions of its theorem (local or global, which norms) were not
  checked here.
- **Solver-in-the-Loop** ([NeurIPS 2020][sitl]) trains corrections through a differentiable solver and reports stable
  rollouts of hundreds of steps, empirically.

**The common pattern:** stability is mostly shown empirically. Where theory exists, it concerns how the correction
enters the solver, not a bound that a running system can check.

## 5. What Dyne can and cannot claim (for the effect study)

**Can claim** (internal wording; public wording is the maintainer's, level 2):
- For contractive schemes, a mixed run's distance from the classical run is bounded by the sum of the learned parts'
  one-step defects. The bound is proven, sharp, checked in CI on Dyne's own solvers, independent of the split, and
  computable on the devices during the run.
- In the tools surveyed, nothing comparable was found. PhysicsNeMo has no coupling guarantee. preCICE guarantees
  convergence of the coupling iteration under conditions, not the stability of a learned participant.

**Cannot claim yet:**
- the same for the wave equation, until the energy-norm version is written and checked;
- anything for nonlinear problems;
- accuracy against the physical truth;
- that the defects stay small on new inputs. The bound reports them, it does not prevent them.

## 6. Suggested next steps (each its own issue)

1. **The wave equation in the energy norm:** state, prove and check the same bound for Dyne's wave scheme. This
   would cover the second solver that stokes uses for its first comparison.
2. **A run-time certificate:** each device reports its summed defect, so a mixed run carries its own error bound.
   For the effect study, this is "accuracy with a guarantee" as a measure.
3. **Comparison runs:** the same mixed chain under a preCICE-style coupling loop, with no bound, against Dyne's
   one-exchange step with the bound, measuring error and messages. Only if the coordinator wants it in the effect
   study.

[fnolbm]: https://arxiv.org/html/2604.27158
[nvblog]: https://developer.nvidia.com/blog/transforming-cfd-simulations-with-ml-using-nvidia-physicsnemo/
[pnres]: https://github.com/NVIDIA/physicsnemo/blob/main/docs/research.rst
[impl]: https://precice.org/couple-your-code-implicit-coupling
[accel]: https://precice.org/configuration-acceleration
[v2]: https://arxiv.org/pdf/2109.14470
[burgers]: https://precice.org/tutorials-partitioned-burgers-1d
[tum1]: https://mediatum.ub.tum.de/doc/1728125/1728125.pdf
[inc]: https://arxiv.org/abs/2511.12764
[sitl]: https://proceedings.neurips.cc/paper/2020/file/43e4e6a6f341e00671e123714de019a8-Paper.pdf
