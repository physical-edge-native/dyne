# A coarse problem on the central machine: what domain decomposition says

- Date: 2026-12-23
- Issues: #486 (step 5), #473
- Written by an AI assistant (Claude Code). Sources checked on 2026-12-23.

This note asks whether Dyne could put the *coarse* part of a split problem (the slow, domain-wide components of the
solution) on the central machine and keep the *fine* part (local detail) on the edge devices, and whether the line
between coarse and fine can be derived from the equations instead of being chosen by hand. No code is changed by this
note. Claims about cited work are limited to what the sources' abstracts, records and official pages state; bounds are
quoted, not re-derived. Sources marked "(excerpt)" were confirmed only through search-result excerpts and bibliographic
records, because the publisher pages (SIAM, Springer, PETSc, hypre, HAL) could not be opened from this session's
network. Related Dyne records: `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md` (slower exchange, steps 4
and 6 of #486) and `crates/dyne-split/src/central.rs` (the three placements with a central device, #473).

## 1. Why one-level methods slow down with many subdomains

Domain decomposition (DD) splits a mesh into N subdomains of size H on a mesh of size h. In a *one-level* method such
as additive Schwarz (each subdomain solves its own local problem on a slightly enlarged, overlapping region and the
local corrections are added), information moves only from a subdomain to its neighbours in each iteration. A change at
one end of the domain needs about N^(1/d) iterations to reach the other end (d = dimension). The slowest error
components are exactly the smooth, domain-wide ones: for heat, the mean temperature and the large-scale modes. Locally
they look almost constant, so no local solve sees them as an error.

The standard theory, collected in Toselli & Widlund (2005, ch. 3) and Dolean, Jolivet & Nataf (2015), states this as a
bound on the condition number κ (ratio of largest to smallest eigenvalue of the preconditioned operator; for the
conjugate gradient method the iteration count grows roughly like √κ):

- one level, overlap δ: κ grows like 1/(H δ), so it grows with the number of subdomains (textbook result; I could not
  open the book itself to confirm the exact statement);
- two levels (local solves plus one small global *coarse* solve on a coarse mesh of size H): κ ≤ C (1 + H/δ), with C
  independent of N, h and H. This bound, for the Laplace problem with standard coarse basis functions, is quoted with
  Toselli & Widlund as its source in Sieburgh, Heinlein, Dwarka & Vuik (2024), which also restates that one-level
  Schwarz methods are not scalable for Helmholtz problems.

With a small overlap (δ of a few h), H/δ becomes H/h: the iteration count then depends on the number of cells per
subdomain, not on the number of subdomains. Non-overlapping methods with a good coarse space reach κ ≤ C (1 +
log(H/h))² (Mandel & Dohrmann 2003 for BDDC, excerpt). The *coarse space* is the set of global functions (one or a few
per subdomain) whose coefficients the coarse problem solves for. Its job is to remove the slow, global error in one
step, so that the local solves only have to remove local error.

## 2. Coarse spaces derived from the operator

Several established coarse spaces are not drawn by hand but follow from the operator or from the local matrices.

- **Nicolaides (1987)**, "Deflation of conjugate gradients with applications to boundary value problems" (SIAM J.
  Numer. Anal. 24(2), 355–365, doi:10.1137/0724027, excerpt). One coarse function per subdomain: the constant,
  restricted to the subdomain (in the Schwarz setting, multiplied by a partition of unity). For a Laplace-type operator
  the constant is the kernel of the local problem with natural (Neumann) boundary conditions, so the choice is dictated
  by the operator. It captures exactly the "mean per subdomain" of a heat field.
- **FETI** (finite element tearing and interconnecting; Farhat & Roux 1991, Int. J. Numer. Meth. Eng. 32, 1205–1227,
  excerpt). Subdomains are torn apart and glued again by Lagrange multipliers. Floating subdomains have local Neumann
  problems that are singular; their kernels (rigid body modes in elasticity, constants in heat) form a coarse problem
  that the method must solve anyway. This is the closest standard counterpart to "the overall attitude of a body": the
  rigid motions of each piece are the coarse unknowns.
- **FETI-DP** (dual-primal FETI; Farhat, Lesoinne, Le Tallec, Pierson & Rixen 2001, Int. J. Numer. Meth. Eng. 50(7),
  1523–1544, doi:10.1002/nme.76, excerpt). A few *primal* values (for example subdomain corners) are kept continuous
  and form the coarse problem; the abstract reports scalability for second- and fourth-order problems.
- **BDDC** (balancing domain decomposition by constraints; Dohrmann 2003, SIAM J. Sci. Comput. 25(1), 246–258,
  doi:10.1137/S1064827502412887, excerpt; theory in Mandel & Dohrmann 2003, Numer. Linear Algebra Appl. 10, 639–659,
  doi:10.1002/nla.341, excerpt). The coarse basis is computed by constrained energy minimization: each coarse function is
  the lowest-energy local function that takes prescribed values on corners or prescribed averages on edges and faces.
  The user chooses the *kind* of constraint; the functions themselves follow from the local matrices.
- **GenEO** (generalized eigenproblems in the overlaps; Spillane, Dolean, Hauret, Nataf, Pechstein & Scheichl 2014,
  Numer. Math. 126, 741–770, doi:10.1007/s00211-013-0576-y, excerpt). Each subdomain solves a small generalized
  eigenproblem that compares its local energy with the energy in the overlap. The eigenvectors with small eigenvalues are
  exactly the local functions that the one-level method cannot handle; they are added to the coarse space. The bound
  then holds for strongly varying coefficients and for systems of PDEs (partial differential equations). This is the
  most complete answer to "derive the coarse space from the equations".
- **Algebraic multigrid (AMG).** AMG builds the coarse levels from the matrix entries alone. Ruge & Stüben (1987, ch. 4
  "Algebraic multigrid" in *Multigrid Methods*, SIAM Frontiers in Applied Mathematics, excerpt) select coarse points
  from the strength of the connections between unknowns. Smoothed aggregation (Vaněk, Mandel & Brezina 1996, Computing
  56(3), 179–196, doi:10.1007/BF02238511, excerpt) groups unknowns into aggregates, uses a piecewise-constant tentative
  interpolation for second-order problems (piecewise-linear for fourth-order), smooths it, and the abstract states that
  "coarse levels are generated automatically".

**High contrast (walls, varying conductivity).** When the conductivity jumps by orders of magnitude, constants per
subdomain are no longer the slow modes. A channel of high conductivity that crosses subdomain boundaries carries a
nearly constant value along itself; an insulating wall inside a subdomain splits it into two nearly independent parts.
Graham, Lechner & Scheichl (2007, "Domain decomposition for multiscale PDEs", Numer. Math. 106, 589–626,
doi:10.1007/s00211-007-0074-1, excerpt) analyse two-level additive Schwarz for such coefficients and show that the
coarse space has to follow the coefficient (multiscale coarse functions) to keep the bound robust. Galvis & Efendiev
(2010, Multiscale Model. Simul. 8, 1461–1483, excerpt; I could not confirm the final title or the DOI) build the coarse
space from local eigenproblems weighted by the coefficient, and the preprint states a condition number independent of the
contrast. The related abstract framework of Efendiev, Galvis, Lazarov & Willems (2011, arXiv:1105.1131, opened) gives
bounds that are independent of the contrast and the mesh size for general symmetric positive definite problems. The
number of coarse functions per subdomain then grows with the number of separate high-conductivity regions it touches.
This is something an automatic method finds, but a hand-made "one constant per device" would miss.

For Dyne this matters directly: the per-face coupling `r_ij` of `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`
is exactly the coefficient these methods read.

## 3. Time-dependent problems: explicit and implicit steps

**Explicit steps (most of what Dyne does today).** In the explicit heat and wave steps, every cell's new value is a fixed
formula of its own and its neighbours' old values. There is no linear system to solve, so there is nothing for a coarse
problem to accelerate. The split is already exact: one exchange of the interface values per step, bit for bit equal to
the unsplit run. Adding a coarse problem would not make an explicit step more correct or faster. Plainly: **for explicit
time stepping, the coarse problem buys no convergence, because there is no iteration to converge.**

What a coarse view could still give in the explicit case:

1. **A cheap summary for the central machine.** The coarse coefficients (for example the Nicolaides mean of each
   subdomain) are a small, assimilated summary of the field: N numbers instead of all cells. This fits the rule that the
   central machine receives assimilated state, not raw data, for forecasting. It is a reduction, not a solver.
2. **A check, or a correction, for conservation under the slower exchange.** With stale interface values, the total
   heat drifts (the gap named in the 2026-12-22 design record). A coarse quantity per subdomain (its total heat) is the
   natural unit to monitor that drift, and possibly to correct it. This is a hypothesis to test, not an established
   result for this setting.
3. **The explicit stability limit.** An explicit heat step needs Δt ≲ h²/(2 d k). The slow modes evolve on time scales
   of about H²/k or L²/k (L = domain size) but are forced to take the small step. Moving to implicit steps removes that
   limit and brings back a linear solve per step.

**Implicit steps.** Backward Euler or Crank–Nicolson for heat solves (I + Δt K) u' = rhs every step. For a large Δt
this system is as hard as a steady problem, and the one-level/two-level picture of section 1 applies: without a coarse
space the iteration count grows with the number of subdomains. For a small Δt the mass term I dominates, the system is
local, and a one-level method already converges in a few iterations. The coarse problem becomes necessary only once Δt
is large compared with H²/k. That is when splitting across many devices needs it.

**Coarse in time.** Parareal (Lions, Maday & Turinici 2001, "Résolution d'EDP par un schéma en temps « pararéel »",
C. R. Acad. Sci. Paris, Sér. I, 332(7), 661–668, doi:10.1016/S0764-4442(00)01793-6, excerpt) combines a cheap coarse
propagator run serially with expensive fine propagators run in parallel over time windows, and iterates. It maps onto
"coarse on the central machine, fine on the devices" in time instead of space. It is relevant only if Dyne wants
forecasts faster than the devices can step, and its iterates equal the serial fine solution only after as many
iterations as there are time windows, so its speedup depends on stopping earlier. That leaves an approximation, not a
bit-exact result.

## 4. Mapping to Dyne

Take N subdomains (devices), m_i coarse functions on subdomain i, and M = Σ m_i coarse functions in total (M = N for
Nicolaides; more for GenEO or high contrast). Consider a two-level additive Schwarz preconditioner inside a conjugate
gradient iteration for one implicit step.

| Part | Where | Per iteration |
|---|---|---|
| Local solve on the overlapping subdomain | device | neighbour exchange of overlap values, as today |
| Restriction of the residual to the coarse space, R₀ r | device computes its m_i entries | m_i values up (8 m_i bytes in f64) |
| Coarse solve A₀ c = R₀ r (A₀ is M × M, factorized once) | central machine | — |
| Coarse correction coefficients | central machine to device | m_i plus the neighbours' coefficients whose support overlaps the device, down |
| Inner products of conjugate gradients | devices compute partial sums; central sums in a fixed order | 2 scalars up, 2 down |

Setup, once per mesh and coefficient field: each device sends its local blocks of A₀ (about m_i × (m_i + Σ neighbours'
m_j) values); for GenEO it first solves its local eigenproblem. Per iteration the upward traffic is O(M) values in
total and O(m_i) per device, independent of the number of cells. Under the PC-free principle, the same structure works
without a PC: because A₀ is small, one device can hold it, or every device can hold a copy and solve it redundantly
after an all-gather of the M restricted values. Both variants are known in the DD literature, and the choice is a
cost trade-off, not a correctness one.

**What "bit-exact against the unsplit run" means here.** The unsplit reference is **not** a direct solve on one
domain and **not** a one-level method. Both differ from the two-level iterate in the last bits and, after a fixed
number of iterations, by the iteration error. The reference must run **the same two-level algorithm on one machine**,
with:

- the same subdomain partition (the preconditioner depends on it) and the same overlap;
- the same coarse basis, computed once and treated as data (GenEO eigenvectors depend on the eigensolver's start
  vectors and thread count; shipping the basis removes that source of difference);
- the same factorization of A₀ and the same order of every floating-point sum: the restriction, the coarse matrix
  assembly, and the inner products, each with one fixed reduction order (for example by subdomain index);
- either a fixed number of iterations, or a stopping test computed from that identically ordered residual norm, so that
  the split and unsplit runs stop at the same iteration.

**What breaks bit-exactness.** Dynamic reduction orders (all-reduce trees chosen at run time, atomics, thread-dependent
sums); stopping at a tolerance when the residual norm is summed in an order that depends on message arrival (one run can
take one more iteration); non-deterministic setup (randomly started eigensolvers, pivoting that depends on threading);
compiler options that change contraction into fused multiply-add on one platform and not on another. Reproducible
summation (Demmel & Nguyen, ARITH 2013, pp. 163–172, excerpt) makes a sum independent of its order at extra cost, but a
fixed order is simpler and is what Dyne does today.

**Loss and delay.** The coarse solve is a global synchronization point every iteration: every device waits for the
coarse correction. Under message loss the iteration must wait or resend. It cannot proceed with a stale coarse
correction without leaving the bit-exact path. This differs from the explicit steps, where only neighbours wait.

## 5. Can the coarse/fine split be derived from the equations?

**(a) Derivable automatically from the operator.**
- For Laplace-type operators (heat, diffusion), the Nicolaides constants: the kernel of the local Neumann problem.
- For elasticity and articulated bodies, the rigid body modes, the kernel FETI uses.
- For varying or high-contrast coefficients, GenEO-type local generalized eigenproblems and coefficient-weighted
  multiscale coarse functions (Galvis & Efendiev). They find how many coarse functions each subdomain needs and what
  they look like.
- Purely from the matrix, AMG coarsening (Ruge–Stüben strength of connection, smoothed aggregation).

**(b) Still a choice.**
- The eigenvalue threshold in GenEO-type methods, and so the number of coarse functions: a trade between coarse size M
  (traffic and central work) and iteration count.
- The kind of BDDC constraint (corners, edges, faces) and AMG strength thresholds.
- In a coupled or nonlinear model (heat with flow, a robot body with contacts), which physical quantities count as slow:
  the operator changes with the state, so a coarse space derived at one state may not hold at another and must be
  recomputed or chosen by physical reasoning.
- For explicit stepping, whether a coarse view is wanted at all (as a summary, a conservation check or a forecast
  input). The equations do not decide that; the use does.

In short: for a linear, symmetric positive definite operator, "what is coarse" can be derived; "how much coarse" still
needs one number, and "coarse for what" in an explicit, coupled model is a design decision.

## 6. Existing implementations

Dyne would not be the first to implement any of this, and nothing here suggests it would be better.

- **PETSc**: PCMG (geometric and algebraic multigrid as a preconditioner) and PCBDDC (Zampini 2016, "PCBDDC: A class of
  robust dual-primal methods in PETSc", SIAM J. Sci. Comput. 38(5), doi:10.1137/15M1025785, excerpt; it includes
  adaptive constraint selection). The PETSc manual pages could not be opened from this session.
- **HPDDM** (GitHub `hpddm/hpddm`, opened): one- and two-level restricted additive Schwarz, FETI and BDD, with GenEO and
  Dirichlet-to-Neumann coarse spaces computed automatically; started by Jolivet and Nataf, with a PETSc interface.
- **hypre** (Falgout & Yang 2002, ICCS 2002, LNCS 2331, 632–641, doi:10.1007/3-540-47789-6_66, excerpt): a library of
  scalable preconditioners including the parallel AMG solver BoomerAMG (Henson & Yang 2002, Appl. Numer. Math. 41,
  155–177, excerpt).

## 7. Limits

- No experiment was run. Every bound is quoted from sources that were mostly seen through excerpts and records only;
  the textbooks themselves were not opened.
- Dyne's present solvers are explicit. Section 4 describes a structure for implicit steps that Dyne does not have; it
  would be new code with a global synchronization point per iteration, which works against Dyne's tolerance of loss and
  delay.
- The bit-exact definition in section 4 checks that splitting does not change the algorithm. It says nothing about
  accuracy against the exact solution, which needs a stated tolerance.
- Microcontroller memory limits the local solves and, for GenEO, the local eigenproblems. Their cost on an ESP32 is not
  known.
- The conservation use of coarse quantities (section 3, item 2) is a hypothesis.
- Nonlinear and coupled models (flow, contact, neural networks) are outside the linear theory cited here.

## Sources

Opened in this session:
- Sieburgh, Heinlein, Dwarka, Vuik (2024), "Coarse spaces based on higher-order interpolation for Schwarz
  preconditioners for Helmholtz problems", arXiv:2408.03571 (full text read: two-level bound with Toselli & Widlund as
  source; one-level non-scalability for Helmholtz).
- Efendiev, Galvis, Lazarov, Willems (2011), "Robust domain decomposition preconditioners for abstract symmetric
  positive definite bilinear forms", arXiv:1105.1131 (abstract page).
- HPDDM repository, https://github.com/hpddm/hpddm (README).

Confirmed via search excerpts and bibliographic records only (excerpt):
- Toselli, Widlund (2005), *Domain Decomposition Methods — Algorithms and Theory*, Springer Series in Computational
  Mathematics 34, doi:10.1007/b137868.
- Dolean, Jolivet, Nataf (2015), *An Introduction to Domain Decomposition Methods: Algorithms, Theory, and Parallel
  Implementation*, SIAM, ISBN 978-1-611974-05-8 (DOI prefix 10.1137/1.9781611974065 seen on a SIAM back-matter page).
- Nicolaides (1987), SIAM J. Numer. Anal. 24(2), 355–365, doi:10.1137/0724027.
- Farhat, Roux (1991), Int. J. Numer. Meth. Eng. 32, 1205–1227.
- Farhat, Lesoinne, Le Tallec, Pierson, Rixen (2001), Int. J. Numer. Meth. Eng. 50(7), 1523–1544, doi:10.1002/nme.76.
- Dohrmann (2003), SIAM J. Sci. Comput. 25(1), 246–258, doi:10.1137/S1064827502412887.
- Mandel, Dohrmann (2003), Numer. Linear Algebra Appl. 10, 639–659, doi:10.1002/nla.341.
- Spillane, Dolean, Hauret, Nataf, Pechstein, Scheichl (2014), Numer. Math. 126, 741–770, doi:10.1007/s00211-013-0576-y.
- Ruge, Stüben (1987), "Algebraic multigrid", ch. 4 of *Multigrid Methods* (ed. McCormick), SIAM Frontiers in Applied
  Mathematics.
- Vaněk, Mandel, Brezina (1996), Computing 56(3), 179–196, doi:10.1007/BF02238511.
- Graham, Lechner, Scheichl (2007), Numer. Math. 106, 589–626, doi:10.1007/s00211-007-0074-1.
- Galvis, Efendiev (2010), Multiscale Model. Simul. 8, 1461–1483 (title and DOI not confirmed).
- Lions, Maday, Turinici (2001), C. R. Acad. Sci. Paris Sér. I 332(7), 661–668, doi:10.1016/S0764-4442(00)01793-6.
- Zampini (2016), SIAM J. Sci. Comput. 38(5), doi:10.1137/15M1025785.
- Falgout, Yang (2002), ICCS 2002, LNCS 2331, 632–641, doi:10.1007/3-540-47789-6_66.
- Henson, Yang (2002), Appl. Numer. Math. 41, 155–177.
- Demmel, Nguyen (2013), "Fast reproducible floating-point summation", ARITH 2013, 163–172.
