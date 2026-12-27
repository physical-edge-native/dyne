# Area D status: the matcher, the partition plan, the exchange settings, the global component (dyne#561)

Written by an AI assistant (Claude Code), 2026-12-27. Agent C assembles `docs/STATUS_REPORT.md` from this file.

## 0. What decides a cut today (main 5371ce5, before this work)

All references are to `crates/dyne-split/src/`.

| Where | What decides the cut | Uses the model's structure? | Uses the devices? |
|---|---|---|---|
| `build.rs` `runs`, `rectangles` | The number of blocks per axis given by the caller (`--parts`, `--nodes`). `n` points in `p` runs: `n / p` each, the first `n % p` one more. | Grid shape only | Count only |
| `partition.rs:24` `weighted_runs` | Consecutive runs sized in proportion to the devices' speeds (largest remainder). | Order of the chain only | Speeds only (compute balance) |
| `partition.rs:58` `best_rectangles` | Among the factorisations of the device count, the one with the fewest border values, for a 5- or 7-point stencil assumed in the code. | Grid size; the stencil is fixed in code | Count only |
| `partition.rs:128` `best_grid_split` | Among equal rectangles and speed-weighted strips, the shortest step by `evaluate` (lib.rs), then fewest bytes. | Through the problem graph's edges and `out_bytes` | Speeds, and the link of each pair (latency, bandwidth) |
| `partition.rs:222` `greedy`, `:384` `multilevel` | Regions grown to each device's share of operations (speed-proportional), refined to lower the cut weighted by `out_bytes`. | Connectivity and value sizes | Speeds, memory, raw-data domain, optional neighbour limit |
| `central.rs` `CentralEdge` | Three fixed candidates (all central, all edge, shared), ranked by `pipeline::Choice::Best`. | Marked vertices | Central flag, raw-data domain |
| `structure.rs:189` `per_limb`, `:203` `mlp_layers` | One device per limb of a body; whole layers in even groups. | Kinematic tree; layers | Count only |
| `pipeline.rs:260` `choose` | `Given`, `Best` (no violation, then step time, then bytes, then first), `Greedy`, `Multilevel`, `Auto`. | As above | As above |

So today a cut is decided by one of: the caller's block counts, compute balance by speed, or the cut size of the
grid's connectivity; `best_grid_split` and `Choice::Best` rank a handful of given shapes by the cost model. Nothing
reads a device map with networks (devices are a flat list with pairwise `Link`s), no edge has a kind
(flux, constraint, information), a time scale or a direction that the partitioner respects (the graph is used
undirected in `neighbours`), no field has a reach, groups cannot be kept together except through raw-data domains,
and the split does not move when only the network between the devices changes unless the caller offers both shapes
as candidates.

What the runtime fixes in code today (`exec.rs`, `threads.rs`, `netrun.rs`, `boards_sim.rs`): the values a device
sends are derived from the problem graph and the split at start (`sends`: each vertex once per other device that
reads it), every step, both ways where edges exist. There is no setting for a halo width, an exchange period, a
direction or a global component; a width or a period other than one is expressed by changing the problem graph or the
model (for example the K-layer halo of `dyne-native`).

## 1. What is in (branch `561-matching-plan`, pull request #565)

| Requirement | State | Where | Checked by |
|---|---|---|---|
| REQ-MATCH-1 (what the model asks for) | Done | `matching::Demand`, `Demand::from_graph` | `tests/matching.rs` |
| REQ-MATCH-2 (what the devices offer) | Done | `matching::Supply`, `Supply::from_device_graph` | `tests/matching.rs`, `tests/partition_equations.rs` |
| REQ-MATCH-3 (laying one on the other) | Done for exact mode | `matching::match_split` | `tests/matching.rs` |
| REQ-MATCH-4 (not by connectivity, balance or devices alone) | Done: the same model on another map, and another equation on the same map, change the split or the exchange settings | `tests/matching.rs`, `tests/partition_equations.rs` | |
| REQ-SP-1 (constraints, groups, raw-data edges never cut; `E_CONSTRAINT_TOO_LARGE`) | Done | `matching::context` | `tests/matching.rs` |
| REQ-SP-3 (one shared flux per face, owned by the lower part) | Recorded in the plan (`kind`, `owner`, `variables`, `guarantees.conservation`, a decision per flux interface). `exec::run_flux` runs a solver written in flux form that way: the owner computes each shared face's flux once and sends it. Dyne's existing solvers are in value form and keep exchanging values: see "Not done" | `plan::build_plan`, `exec::FluxModel`, `exec::run_flux` | `tests/plan.rs`, `tests/plan_run.rs` |
| REQ-SP-4 (global component, `E_GLOBAL_WITHOUT_COARSE`) | Done | `plan::build_plan`, `global::solve_plan` | `tests/plan.rs`, `tests/global_poisson.rs` |
| REQ-SP-7, exact mode (`T`, ties, `parts = all` and `auto`) | Done; exact for small inputs, a deterministic heuristic for large ones | `matching::match_split` | `tests/matching.rs` |
| REQ-SP-8 (reasons) | Done except `geometry` as a source (the share of edges a shape removed is known per field, not per interface) | `plan::decisions` | `tests/partition_equations.rs` |
| REQ-SP-9 (order of one-way coupled fields) | Done | `Matching::order`, `plan.order` | `tests/plan_run.rs`, `tests/partition_equations.rs` |
| REQ-SP-5 (memory at 90 %), REQ-SP-6 (pins), REQ-MAP-9 (sensor devices), REQ-MAP-7 (shared wireless bandwidth) | Checked by the matcher although they are later stages: `E_INFEASIBLE_MEMORY`, `E_PINNED_CONFLICT`, `E_NO_SENSOR_DEVICE`, `E_INFEASIBLE_BANDWIDTH`, `E_TOPOLOGY_DISCONNECTED` | `matching` | `tests/matching.rs` (memory, bandwidth, constraint) |
| REQ-PLAN-1 (`plan.json`) | Done; see the open questions for the keys the instructions leave open | `plan::PartitionPlan::to_json` | `tests/plan.rs` |
| REQ-EXC-1 (exchange settings) | Done | `plan::build_plan` from `matching::Direction` | `tests/plan.rs`, `tests/partition_equations.rs` |
| REQ-EXC-2 (the runtime follows the plan; measured equals planned; `E_PLAN_INVALID`) | Done for the sequential executor, the one with a thread per device and the virtual network (loss, delay, reordering). Not for the simulated boards | `exec::run_table`, `threads::run_threads_table`, `netrun::run_virtnet_table`, `pipeline::run_partitioned`, `plan::PartitionPlan::exchange_table`, `verify`, `expected_exchange` | `tests/plan_run.rs` |
| REQ-GL-1 (summary up, coarse problem, correction down, one device) | Done on the Poisson equation | `global::solve_plan` | `tests/global_poisson.rs` |
| REQ-DET-1 | Integers, rationals and fixed point in every decision; ordered containers; the same bytes on repeated runs | | `tests/plan.rs`, `tests/matching.rs` |
| REQ-MAP-1 (the generated map of `--nodes` is recorded) | Done: `analysis.notes` | `plan::partition_graph` | `tests/partition_equations.rs` |
| REQ-ERR-2 (no partial output) | `plan::Partitioned::write` stages `plan.json`, the parts and `resource.yaml` with agent C's `StagedDir` | | not yet tested here |

One call for everything: `plan::partition_instance(template, instance, device map, settings, options)` and
`plan::partition_graph(graph, device map, settings, provenance, options)`.

## 2. Not done, and what is next

- **The existing runtimes.** `exec::run`, `threads::run_threads` and `netrun::run_virtnet` now build the table their
  code had fixed (`ExchangeTable::from_split`) and run through the table path, so every existing bit-exact test
  exercises it. `pipeline::run_partitioned` runs a plan. `boards_sim` (the simulated boards running `split-actor`) and
  `pipeline::split_and_run_on_boards` are unchanged: a board's configuration (`board::BoardConfig`) is still made from
  the problem graph and the split, with one exchange per step. `PartitionPlan::board_split` hands a plan's parts to
  the boards when the plan's exchange is exactly that, and stops with `E_MODE_UNSUPPORTED` otherwise (another period,
  an iterative field, a global component). Next: make the board configuration from the plan's settings.
- **Flux form for the built-in solvers (REQ-SP-3).** `exec::run_flux` runs a solver given as fluxes through faces,
  with the shared flux computed once by the lower part, bit-exact against one device. The built-in solvers (heat,
  wave, the actors on the boards) are in value form: both sides read the two values of a face. They are not
  rewritten, so that today's bit-exact reference results stay; for them the plan's `owner` and `variables` describe
  the interface, and the exchange carries values. In flux form the traffic of an interface is `variables` fluxes
  one way and the other part's border values the other way, which equals the plan's `bytes_a_to_b` and
  `bytes_b_to_a` only when every border unit has one face on the interface (a straight cut of a nearest-neighbour
  stencil).
- **Real-time mode, the cloud rule (REQ-MAP-10), positions as the first placement (REQ-MAP-4), power budget
  (REQ-MAP-6 beyond recording `power_w`), fallback plans** — later stages; `fallbacks` is empty.
- **REQ-GL-2** (iteration count nearly constant in the number of parts) and the estimate of the iteration count:
  not for today. The coarse space is one constant per part and the smoother is Jacobi.
- **Reading `plan.json` back**: `PartitionPlan::from_json` reads what `to_json` wrote (the same plan back, the same
  bytes again) and refuses another version with `E_PLAN_VERSION`. A command that runs a directory (`dyne run out/`)
  is not written.
- **Large graphs.** Every candidate is evaluated in full (`O(edges)`), so the improvement step is bounded by a number
  of evaluations (`Settings::refine_limit` and 3 * 10^8 edge visits). Measured on this container (release build): heat on 64 by 64
  points over 6 devices 0.3 s; 32 by 32 over 100 devices 2.4 s; 128 by 128 over 16 devices and 32 by 32 by 16 over 8
  devices tens of seconds before the bound was added, not measured again after it.

## 3. A plan's decisions (example for the status report, section 20 item 5)

Heat on a 16 by 8 grid, two pairs of computers joined by a thin wireless network
(`tests/partition_equations.rs`, `TWO_GROUPS`). Print it with:

```
cargo test -p dyne-split --test partition_equations -- --nocapture print_example
```
