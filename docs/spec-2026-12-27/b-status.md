# Area B status: the coupling graph and the equation templates (dyne#561)

Written by an AI assistant (Claude Code), 2026-12-27. Branch `561-coupling-graph`, pull request #564.

## Before this work (section 0.3 of the instructions, the items that concern this area)

- Item 2, the unit of splitting for a dense network: `build::mlp` makes one vertex per input and per row of a
  layer (a neuron with its weights and bias). A layer can be split between devices by rows (`build::mlp_rows`,
  `structure::mlp_layers` for whole layers). A row is never split: its sum stays on one device, which keeps the
  result bit-exact.
- The problem form was `Problem` with `Vertex` (operations, memory, bytes sent, owner of raw data) and, per input,
  an optional `f64` coupling. It had no kind of coupling, no time scale, no fields, no reach, no groups, no pins,
  no file form and no hash.

## In

| Requirement | Where | Check |
|---|---|---|
| REQ-IR-2, 3, 4 | `coupling.rs`: `Unit`, `Coupling`, `Field`, `Reach`, `CouplingGraph` | `coupling::tests` |
| REQ-IR-5 | `dcg.rs`: `to_text`, `canonical`, `sha256_hex`, `from_text` | `dcg::tests::round_trip_is_byte_identical`, `hash_ignores_registration_order_and_labels`, `hash_sees_every_attribute` |
| REQ-IR-6 (the library part) | `dcg::read_file`, `dcg::from_text` | `dcg::tests::the_reader_is_forgiving_about_form_and_strict_about_content` |
| REQ-IR-1 | `entries.rs`: `builtin`, `vertex_model`, `dense_network` and `mlp`, `mjcf` | `entries::tests` |
| REQ-TPL-1, 2, 3 | `template.rs`: `FieldTemplate`, `Template`, `ProblemInstance`, `instantiate` | `template::tests` (factor per coupling, separate hashes, the display name changes nothing) |
| REQ-TPL-4, first two rules | `instantiate` | `template::tests::solids_part_the_room_and_openings_join_it` |
| REQ-TPL-4, third rule | `template::rebuild`: computes again only the couplings within one stencil of a changed place; the result equals `instantiate` | `opening_a_door_rebuilds_only_around_it`, `a_changed_coefficient_rebuilds_only_around_it_and_a_changed_grid_everything` |
| REQ-AN-3 | `template::equations::{heat, wave, vibration, lbm}` | `heat_has_the_analytic_attributes`, `wave_vibration_and_lbm`, `coefficients_that_vary_give_a_factor_per_coupling` |
| REQ-AN-2, REQ-AN-1 (the representative point is recorded) | `entries::vertex_model_analysed`: central differences with the fixed step 1/1024 at the model's initial state | `entries::tests::strengths_measured_on_the_model` |
| REQ-AN-4 | `entries::dense_network` | `dense_network_follows_the_weights` |
| REQ-AN-5 | `entries::mjcf` | `mjcf_gives_joints_tree_and_groups` |
| Section 21, the seven equations | `template::equations` | `the_seven_equations_differ_in_structure` |
| REQ-IN-4 (uniform coefficients, box), for every template of `template::equations` | `problem_file.rs`: `parse`, `read_file`, `ProblemFile::{template, graph}`; `entries::equation_template` | `problem_file::tests` (same graph, template and instance hashes as the same values in code, for all nine kinds) |
| Arithmetic of the equations a problem file names (heat, wave, vibration, anisotropic diffusion, upwind advection, fourth order, the one-way pair) | `solvers.rs`: `GridSolver` (a `VertexModel`), `poisson_rhs` | `tests/problem_solvers.rs`: each bit-exact against one device under the matcher's split for 2 and 4 devices, in 1, 2 and 3 dimensions, with both executors; a Poisson file through `global::solve_plan` |
| Initial values of a problem file (question A-13), named patterns only | `problem_file::Initial` (`centre_block`, `zero`) | `problem_file::tests::initial_patterns_and_extras` |
| Series J control | `CouplingGraph::stripped` | `coupling::tests::stripped_takes_the_attributes_away` |
| REQ-ST-2 (values only, no stop) | `template::stability` | used in the tests above |

All of it is `no_std` with `alloc` (`cargo build -p dyne-split --no-default-features`), except `dcg::read_file`
and `entries::mlp`, which need `std`.

## Not in

- REQ-IR-6, the command-line flag `--from-graph`: the reader is here; the flag belongs to the commands.
- REQ-AN-2 by dual numbers: not done; the fixed-step central difference is (`entries::vertex_model_analysed`).
- Arithmetic for `lbm` (it is in dyne-native), and for coefficients per place and solid cells: `GridSolver::new`
  stops with `E_MODE_UNSUPPORTED`; the plan can still be made.
- Initial values from a file, and a fixed boundary's value other than 0: proposed in `b-questions.md`, not done.
- REQ-IN-4 with a coefficient per place from a file, and REQ-IN-7 (shape from a voxel file): refused with
  `E_BAD_INPUT`, not ignored; such a `ProblemInstance` is built in code.

## Deviations

See `b-mapping.md` (names and choices) and `b-questions.md`.
