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

## 1. Progress

(updated below as the items of the brief land)
