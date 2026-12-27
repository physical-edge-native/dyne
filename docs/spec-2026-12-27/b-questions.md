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
