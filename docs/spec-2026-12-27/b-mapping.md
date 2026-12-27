# Area B mapping: names and choices (dyne#561)

Written by an AI assistant (Claude Code), 2026-12-27.

## Names

| In the instructions | In the code | Note |
|---|---|---|
| `CouplingGraph` | `dyne_split::coupling::CouplingGraph` | Built with `CouplingGraph::new(fields, units, couplings)`; immutable and in canonical order afterwards |
| `Unit` | `coupling::Unit` | Extends `Vertex`: `compute` is `ops`, `memory` is `memory`. `CouplingGraph::to_problem` gives the `Problem` back, so `evaluate`, `check` and the executors work on any coupling graph; `CouplingGraph::from_problem` goes the other way |
| `Coupling` | `coupling::Coupling` | Extends `Problem::inputs` and `Problem::couplings` |
| `Field`, `reach` | `coupling::Field`, `coupling::Reach` | |
| `FieldId`, `UnitId`, `GroupId` | `u32`, `u64`, `u64` | |
| `DeviceId` (of `pin`) | `String` | The device's `id` in the device map |
| sensor kind | `String` | As in the device map's `sensors` |
| rational | `rational::Rational` | Non-negative, 128-bit parts, lowest terms, every operation checked |
| `timescale_s` | `coupling::Timescale` | `Seconds(Rational)` or `Inf` |
| `kind` | `coupling::Kind` | `Flux`, `Constraint`, `Info`; `flux`, `constraint`, `info` in files |
| `FieldTemplate` | `template::FieldTemplate`; a problem's set is `template::Template` (fields and the links between them) | |
| `ProblemInstance` | `template::ProblemInstance` | |
| `instantiate` | `template::instantiate` | Returns `Instantiated`: the graph, both hashes, what the shape and the coefficients removed, notes |
| `stencil` | `FieldTemplate::stencil: Vec<StencilEntry>` | |
| `strength`, `timescale` of a template | `StencilEntry::strength`, `StencilEntry::timescale` (`template::Formula`) | Kept per stencil entry, so that an equation with a different coefficient per axis or a wide stencil with different weights is one template |
| `stability` | `FieldTemplate::stability: Vec<Stability>`; evaluated by `template::stability` | |
| `solve`, `in_solid` | `coupling::Solve`, `template::InSolid` | `solve` is also on `Field`, because the exchange settings need it from the graph |
| `.dcg` | `dcg::{to_text, from_text, read_file}` | |
| graph hash | `dcg::sha256_hex` | |
| `template_sha256`, `instance_sha256` | `Template::sha256_hex`, `ProblemInstance::sha256_hex`; also in `Instantiated` | |
| an equation by name | `entries::equation_template(kind, source_every)`, `entries::EQUATIONS` | The four built-in solvers and the five other templates |
| the equations' arithmetic | `solvers::GridSolver` | A `VertexModel` on `ProblemFile::graph()`'s problem |
| the four entries | `entries::{builtin, vertex_model, dense_network, mlp, mjcf}` | |
| error `E_BAD_INPUT` | `coupling::GraphError { code, place, reason }`, with `From<GraphError> for error::SplitError` | |

## Additions to the instructions' attributes

- `Coupling::base` and `Coupling::factor`: the strength is `base * factor`, both kept (REQ-TPL-3). Graphs that do
  not come from a template have `factor = 1`. The file writes `strength`, `base` and `factor`.
- `Coupling::span`: how many units away the source is along the field's structure (2 for the far point of a wide
  stencil). The halo an interface needs is the largest span among the couplings that cross it (REQ-EXC-1).
- `Field::solve`, `Field::conserved`: copied from the template, for `per_step` and the conservation guarantee.
- `Field::label`: a name for people. It is not in the canonical bytes or the hash and nothing is decided on it
  (REQ-TPL-3, last rule).
- `FieldTemplate::every`: a field updated every N steps (a slow field coupled one way into a fast one).
- `Stability::axis`: a condition that belongs to one axis is left out on a grid without that axis.
- `StencilEntry::upstream`: marks an entry as being on the upstream side of the flow along an axis; the offset is
  mirrored when the instance's flow along that axis is negative.

## Choices

- **The `.dcg` layout** is canonical JSON: keys in a fixed order, one unit, coupling or field per line, exact
  numbers as strings `"n/d"`. The reader also accepts keys and lists in any order, decimals (`0.2` is exactly
  `1/5`) and missing optional keys. An unknown key is an error.
- **The hash** is the SHA-256 of the canonical text without labels.
- **Exact numbers**: 128-bit rationals. A decimal in text is read exactly. An `f64` (a network's weight) is taken
  at its exact binary value; a value that does not fit in 128 bits (below about 1e-22 with a full mantissa) is an
  `E_BAD_INPUT`, not a rounded value.
- **One rounding**: a time scale with a square root (`sqrt(m / k)`) is exact when both parts are squares, else
  rounded down to a multiple of 2^-32 s. `Instantiated::notes` says so.
- **Unit numbering of a template's graph**: field after field; within a field the grid points with x fastest,
  skipping solid points of a field that is absent in solids. Positions are the origin plus index times spacing.
- **A coefficient on a face** between two grid points is the harmonic mean of the two values (zero if either is
  zero), the same from both sides, so a shared flux has one strength.
- **A coupling of strength exactly zero is not made**: the value is not read. This is what
  `Problem::set_couplings` does today and what REQ-AN-4 says for a zero weight. `FieldProvenance` counts them
  (`removed_by_coefficient`), next to those the shape removed (`removed_by_geometry`).
- **A wide stencil across a thin wall**: for a field absent in solids, a coupling whose straight way passes a
  solid point is not made.
- **Templates are written for three dimensions**; on a grid of fewer, entries along the missing axes are left out.
  Formulas may use `ndim`.
- **Boundaries**: `insulated` and `fixed` make no coupling out of the grid; `periodic` wraps.
- **Dense network**: units numbered as `build::mlp` (inputs, then each layer's rows), one field per layer, costs
  as `build::mlp`, time scale `Inf`, 8 bytes per activation.
- **MJCF**: unit 0 is the trunk, unit `1 + j` joint `j` as `structure::Body`. `<equality><joint>` ties two joints;
  `<connect>` and `<weld>` tie the units that move `body1` and `body2`. A group's number is its smallest unit.
  The parent-child strength is a declared value (1 by default): the joint tree alone gives no Jacobian.
- **Poisson template**: couplings of kind `Flux` with strength `1 / (2 d)` (one sweep) and time scale `dt`; reach
  `Global`; solve `iterative`.
- **Lattice Boltzmann template**: nine directions in 2D, nineteen in 3D; strength 1; 24 bytes across a face and 8
  across an edge.

## Shared code

- `sha256.rs` is area A's file; this area uses its `sha256_hex`.
- `json.rs` (this area) is a reader that keeps numbers as text, for `.dcg`. `error::Json` and
  `error::write_json_string` (area C) write error details. They differ in purpose and both stay for now; the
  string escaping is written twice (`json::write_str`, `error::write_json_string`) and could become one.
- `structure.rs`: `tags`, `attr` and `Tag` became visible in the crate, and `Tag` keeps the tag's text, so that
  `entries::mjcf` reads `<equality>` with the same reader.
