# Area B open questions (dyne#561)

Written by an AI assistant (Claude Code), 2026-12-27. Each has the choice made so that work could go on.

1. **The `.dcg` file layout.** The instructions name the file and the canonical order but not the layout. Chosen:
   canonical JSON (see `b-mapping.md`). If the test cases carry `.dcg` files in another layout, the reader
   changes; the graph type does not.
2. **Is a field's display name part of the graph file?** Chosen: the file may carry it (`label`), the hash and
   the canonical bytes do not.
3. **A coupling of strength exactly zero** (a zero weight, an insulating cell of a field that exists in solids).
   Chosen: not made, and counted. The other reading of REQ-TPL-4 ("make the unit and compute the strength there")
   would keep it with strength 0.
4. **The coefficient on a face** when the coefficient is given per grid point. Chosen: the harmonic mean.
5. **The unit of `Decaying { length }`.** Chosen: grid spacings of the field (a rational).
6. **Strength and time scale of an MJCF parent-child coupling.** The instructions give the kind (`Flux`) only.
   Chosen: declared by the caller, 1 and `Inf` by default.
7. **Time scale of a dense network's coupling.** Not in REQ-AN-4. Chosen: `Inf`.
8. **Kind and time scale of the Poisson couplings.** Chosen: `Flux`, `dt`.
9. **Weights too small for an exact 128-bit rational** (below about 1e-22). Chosen: `E_BAD_INPUT` rather than
   rounding. If such weights occur in real models, the strength needs a wider exact form.
10. **Running a dense network from its coupling graph.** `MlpVertices` reads every input of a row, zero weights
    included, so it runs on `build::mlp`'s problem. The coupling graph leaves zero-weight couplings out
    (REQ-AN-4), so a run on `CouplingGraph::to_problem` needs a model that skips them. Not changed today.
11. **Additions to the problem file of section 15.2.** The section's form names four kinds and has no place for a
    velocity, for the one-way pair's interval or for initial values. Added, all optional, so that every file of
    the section's form reads as before: the kinds `anisotropic_diffusion`, `advection_upwind`, `poisson`,
    `fourth_order`, `one_way_pair`; `[flow] velocity = [vx, vy]` (metres per second, with sign);
    `[problem] source_every = N`; `[initial] pattern = "..."`. Are these names acceptable?
12. **Initial values (area A's question A-13).** Proposal, smallest form first:
    - `[initial] pattern = "centre_block"` (1 in the central third along every axis, 0 elsewhere; also the meaning
      of a file without `[initial]`, which is what `dyne-split-run --problem` did before) or `"zero"`.
      **Implemented.** The pattern is kept beside the instance and is in no hash: it does not change the graph or
      the split.
    - `[initial] file = "u0.f64"`: little-endian `f64` values, one per grid point, x fastest, with
      `sha256 = "..."` beside it, checked on reading and recorded in the plan's `input`. **Not implemented**; the
      key is refused with `E_BAD_INPUT`.
    - `[boundary] value = 0.0` for the value outside a `fixed` boundary. **Not implemented**; the value is 0.
    For `poisson` the pattern is the source term `f` (`solvers::poisson_rhs`).
13. **When a slow field is updated.** The one-way pair's source is updated in the last step of every
    `source_every` steps (steps `s` with `(s + 1) % source_every == 0`), which is the executor's convention for
    update intervals (`exec::ExchangeTable::interval`), so that a run with and without the plan's exchange table
    gives the same bits.
