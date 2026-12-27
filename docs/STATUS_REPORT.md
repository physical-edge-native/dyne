# Status report: the split rework (issue #561)

Written by an AI assistant (Claude Code), 2026-12-27. Assembled by `docs/spec-2026-12-27/assemble.py` from
`status-head.md` and the files `<area>-status.md` in `docs/spec-2026-12-27/`; edit those, not this file. The
requirement numbers (`REQ-…`, `INV-…`) are those of the maintainer's instructions of 2026-12-27 (dyne-private
`docs/2026-12-27-dyne-split-instructions.md`). The areas: A the device map, B the coupling graph and templates,
C errors and ONNX, D the matcher, the partition plan and the global component.

## 1. Tests that pass

The maintainer's test cases have not arrived yet. The repository's own check (`scripts/ci-check.sh`) on the
integration branch `spec-2026-12-27`: see "Checks on the integration branch" below.

## 2. Tests that do not pass

None recorded yet.

## 3. Points that differ from the instructions

See `docs/SPEC_MAPPING.md`; each area lists its own.

## 4. Open questions

See `docs/OPEN_QUESTIONS.md`.

## 5. An example of a partition plan

Not available yet.

## Checks on the integration branch

| Commit | `scripts/ci-check.sh` | Notes |
|---|---|---|
| 79dc9d7 | one failure | `cargo doc`: `coupling.rs` linked to a module (`dcg`) that landed in a later commit; fixed by that commit. Steps 49 and 50 skipped (they need rustc 1.97.0, not installed where this ran) |

## Area C: the state before the work (section 0.3 of the instructions)

Facts about `main` at commit 5371ce5, read from the source. Paths are from the repository root. "Not present" means
that no code for it was found.

### 1. What decides where dyne-split cuts

Nothing in dyne-split reads a description of the devices from a file; a caller gives a number of devices (or their
speeds) and picks one of these rules.

- **Even counts of points.** `build::runs` (`crates/dyne-split/src/build.rs:22`) cuts `n` points into `p` runs of
  `n / p` points, the first `n % p` runs one more. `build::rectangles` (`build.rs:101`) applies it along each axis.
  The simulators use it: `crates/dyne-sim/src/main.rs:1619` (`--nodes`), `crates/dyne-sim2d/src/main.rs:597`
  (`--px`, `--py`), `crates/dyne-native/src/decomp.rs:115`.
- **Counts of points in proportion to the devices' speeds.** `partition::weighted_runs`
  (`crates/dyne-split/src/partition.rs:24`), used for strips of a grid (`partition.rs:104`) and by
  `--weights` / `--weights-x` / `--weights-y` of the simulators (`dyne-sim/src/main.rs:1618`,
  `dyne-sim2d/src/main.rs:596`).
- **The shape with the shortest step in a cost model.** `partition::best_rectangles` (`partition.rs:58`) picks the
  numbers of blocks per axis with the least border traffic; `partition::best_grid_split` (`partition.rs:128`) picks,
  among equal blocks and speed-sized strips, the one with the shortest step by `evaluate` (compute time, bytes on each
  link, link latency).
- **General graph partitioners**, kept as a baseline: `partition::greedy` (`partition.rs:222`; regions grown to a
  share of the operations in proportion to speed, then refined to lower the cut weighted by value sizes) and
  `partition::multilevel` (`partition.rs:384`).
- **Choosing among candidates.** `pipeline::choose` (`crates/dyne-split/src/pipeline.rs:262`): first the splits that
  break no hard constraint, then the shortest step by the cost model, then the fewest bytes, then the earliest
  candidate.

Edges carry an optional coupling strength (`Problem::couplings`, `crates/dyne-split/src/lib.rs:84`); in the default
mode it is used only to drop inputs whose coupling is exactly zero. Edge kinds (flux, constraint, information), time
scales, fields and their reach are not present. A constraint that keeps two vertices together is not present, apart
from the rule that raw data stays in its owner's domain (`Violation::RawPlacement`, `RawSent`, `lib.rs:241`).

### 2. The unit of a split of a dense network

One vertex is one **unit**: one input, or one output row of a layer (its weights, its bias and its sum)
(`build::dense`, `build.rs:131`; `build::mlp`, `build.rs:165`). A layer can therefore be divided between devices:
`build::mlp_rows` (`build.rs:201`) puts the rows of every layer in consecutive blocks on the devices. Whole layers
per device are also possible (`structure::mlp_layers`, `crates/dyne-split/src/structure.rs:203`). The sum of one row
is never divided between devices, which is why the result is bit-exact (`build.rs:126-130`). Running it:
`mlp_model::MlpVertices` (`crates/dyne-split/src/mlp_model.rs:23`), one step per layer; tests
`crates/dyne-split/tests/mlp_split.rs`. The edges do not carry the weights' absolute values, and a weight of exactly
zero still gives an edge.

### 3. Split training (gradients)

Present only as a demonstration with threads on a PC, outside dyne-split:
`crates/dyne-native/src/split_train.rs` (lines 1-3, 14-21). A small learned stencil (5 inputs, one hidden layer) is
trained by full-batch gradient descent. The **data** are split by region; every device holds all the parameters, so
the network itself is not split. The parameters after training are bit-identical for 1, 2, 4 and 8 devices (test at
`split_train.rs:360`; checked in `scripts/ci-check.sh`). Gradients are not compared directly between split and
unsplit runs, only through the resulting parameters.

dyne-split itself has no training: `exec::VertexModel` (`crates/dyne-split/src/exec.rs:27`) has a forward update
only, and `MlpVertices` is inference. `crates/mlp-train-actor` trains inside one device. Training on boards with
messages is not present.

### 4. Describing the devices

There is no input file for devices. Not present: `device.yaml`, `resource.yaml`, networks as objects with members, a
device's class, position, sensors or numeric format.

What exists is a Rust type that the caller fills in: `Device` (operations per second, memory, joules per operation,
power budget, owner domain, central or not; `crates/dyne-split/src/lib.rs:146`), `Link` (a pair of devices, bytes per
second, latency, loss, joules per bit; `lib.rs:163`) and `Devices` (`lib.rs:178`). `check` tests memory, deadline,
power, raw data and missing links against them (`Violation`, `lib.rs:232`).

On the command lines the devices are placeholders made from a count:

- `dyne-split-run --devices N --device-kib K` (`crates/dyne-split/src/bin/dyne-split-run.rs:3`, figures at lines
  17-18);
- `dyne-split-plan --devices N` and `--split` with a list of speeds
  (`crates/dyne-split/src/bin/dyne-split-plan.rs:94`, `:150`, `:200`);
- `dyne-split-compare --devices`, `--us-per-point`, `--rtt-ms`, `--bytes-per-s`
  (`crates/dyne-split/src/bin/dyne-split-compare.rs:184-188`);
- `--parts X,Y,Z` of `dyne-native-flow3d` (`crates/dyne-native/src/bin/dyne-native-flow3d.rs:137`), `--nodes` of
  dyne-sim, `--px` / `--py` and the weights of dyne-sim2d.

### 5. Detecting a failed device and switching to another assignment

- **Detection: present** in the 2D simulator and the firmware, not in dyne-split. `dyne-sim2d --fail / --return /
  --detect-ms / --detect pc|neighbour` (`crates/dyne-sim2d/src/main.rs:43-48`). On hardware the PC learns that a
  device is gone from the MQTT last-will message (`node-esp32/main/dyne_mqtt.c:156-165`,
  `scripts/rejoin_announcer.py`); a device that waits too long for a neighbour only reports it
  (`node-esp32/main/node_v2.c:1261-1263`). There is no periodic heartbeat between devices.
- **What the others do: they go on without the region.** The neighbours close the face (zero gradient) and the
  failed region is a hole in the result (`dyne-sim2d/src/main.rs:37-41`, `node_v2.c:551-561`). In dyne-split a leave
  is given in advance, not detected, and the neighbours keep the last values received (`exec::Schedule`,
  `crates/dyne-split/src/exec.rs:134-142`).
- **Rejoining: present.** The same device takes the same region again from initial values
  (`dyne-sim2d/src/main.rs:43-48`, `node-esp32/main/dyne_member_core.c:46-53`).
- **Switching to another assignment: not present.** No code computes a new split of a failed device's points over
  the remaining devices, and no fallback plan is computed in advance. dyne-sim states that recovery from a permanent
  failure is outside its scope (`crates/dyne-sim/src/main.rs:13-14`).

### 6. An unsupported ONNX operator today

The importer is Python: `scripts/onnx_import.py`. It counts the operators outside its list of 16
(`SUPPORTED_OPS`, line 59) before anything else (line 98) and raises an error whose text lists **every** unsupported
operator with its count (lines 99-104). The command prints that text in Japanese to standard error and exits with
status 2 (lines 405-407); the output file is opened only after a successful conversion (line 408), so nothing is
written.

What is missing against REQ-IN-5 and REQ-ERR-1: the error is plain text, not JSON with a code; the name of the first
node is not given; the check is in Python, not Rust (INV-6). A supported operator in an unsupported position (for
example `Clip` in the middle of the network) is refused with other plain-text messages.

### 7. A 10 GB ONNX model with external weights

Not possible, and not measured. `onnx.load` (`scripts/onnx_import.py:373`) reads the whole model with its external
data into memory; every weight is then copied to a numpy array (line 106) and again to f64 (lines 142, 193), so the
peak is a small multiple of the model's size. No measurement of the peak exists.

Independently of memory, only a plain chain of dense layers is accepted, and the model format and loader are sized
for microcontrollers: at most 8192 parameters, 16 layers and width 256 (`crates/mlp-core/src/lib.rs:65-72`);
`dyne-split-run` refuses a `.dynm` file larger than `LOAD_CAP`, about 66 KiB (`mlp-core/src/lib.rs:82`,
`crates/dyne-split/src/bin/dyne-split-run.rs:63`).

### 8. Conversion to a numeric format for microcontrollers

Not present. Everything computes in f64: the solvers' state (`crates/heat1d-actor/src/lib.rs:60`,
`crates/heat2d-actor/src/lib.rs:74`, `crates/split-actor/src/lib.rs:93`), the interface messages
(`crates/dyne-wire/src/lib.rs:29-31`) and the network (`crates/mlp-core/src/lib.rs:39`). The only smaller format is
storage: a `.dynm` file may hold its weights as f32 (flag bit 0, `mlp-core/src/lib.rs:19`;
`scripts/onnx_import.py --dtype f32`), and they are widened to f64 before use. Fixed point is discussed in
`docs/2026-11-11-edge-physics-design.md:151` and not implemented. 8-bit quantisation is not present.

### 9. Recording a run and replaying it

Two separate things exist.

- **Recording external inputs of real devices and replaying them in the simulator.** The firmware publishes the
  sensor inputs it gave its solver, with step numbers, and checksums of its state
  (`node-esp32/main/node_v2.c:50-53`); `scripts/hw_replay.py` records them and `dyne-sim2d --replay` replays them and
  compares the checksums per device (`crates/dyne-sim2d/src/replay.rs:6-12`). Interface messages are **not**
  recorded; the simulator computes them again. The comparison is at the checked steps (every 50 by default), per
  device, not per point. The CI checks it with a synthetic record; a run recorded on real devices has not been
  replayed yet (`docs/STATUS.md:432-434`).
- **Finding the first difference by running again.** When a split run and the single-device run differ,
  `pipeline::first_difference` (`crates/dyne-split/src/pipeline.rs:14-20`, `Difference` at `:173`) runs both again
  from the start and bisects to the first step and vertex that differ. Nothing is recorded.

A record of the interface messages of a split run, and its replay on one computer, are not present in dyne-split.

### What is in now (area C)

| Requirement | State | Where |
|---|---|---|
| REQ-ERR-1: every failure is a code, a message and details, as JSON on standard error | Done for the new paths: `SplitError`, 24 codes, canonical JSON. The existing commands' own plain-text errors are unchanged (open question C-4) | `crates/dyne-split/src/error.rs` |
| REQ-ERR-2: no partial output | Done as helpers: `StagedDir`, `write_file_atomic`; used by the new commands | `error.rs` |
| REQ-IN-5, today's part: unsupported ONNX operators | Done: `E_UNSUPPORTED_OP` with every operator, its count and its first node; checked in Rust; the Python importer calls it first and writes nothing on failure. CI step 90 | `crates/dyne-split/src/onnx_ops.rs`, `bin/dyne-onnx-ops.rs`, `scripts/onnx_import.py`, `scripts/onnx_unsupported_check.py` |

Not done (not in today's scope): the opset, data-type and dynamic-shape checks of REQ-IN-5; large models with
external weights (REQ-IN-6); the importer itself is still Python.

## Area A (the device map): status

Written by an AI assistant (Claude Code), 2026-12-27. Part of #561; agent C assembles `docs/STATUS_REPORT.md`
from this file.

### What was there before (question 4 of section 0.3 of the instructions)

"Is there a way to enter the devices' configuration (speed, memory, network)? What is there besides `--parts`?"

- **In the library, yes; from a file, no.** `dyne_split::Devices` (a list of `Device`: operations per second,
  memory, energy per operation, power budget, owner, central or not; and a list of `Link`: bytes per second,
  latency, loss, energy per bit) is the input of the cost model (`evaluate`, `check`). It is built in Rust code.
  `dyne_split::placement::Placement` holds positions, zones and one radio reach for all devices.
- **On the command line, only numbers.** `dyne-split-run --devices N` and `dyne-split-plan --devices N` take a
  count of equal devices with placeholder figures written in the code (`--device-kib` sets one memory size for
  all). `dyne-split-compare` takes `--devices N`, `--us-per-point`, `--rtt-ms`, `--bytes-per-s`: one speed and one
  link for all. `dyne-split-plan --split rect:PXxPY` and `dyne-native`'s `--parts` take a grid of equal regions.
- There was no file format for devices, no networks as such (only pairwise links), no defaults per class of
  device, and nothing that records what was observed while running.

### What is in now

| Requirement | State | Where |
|---|---|---|
| REQ-MAP-1: the device map is required | Library: done. `DeviceMapInput::resolve(device_yaml, nodes)` stops with `E_NO_DEVICE_MAP` when neither is given; a number of devices only generates a device map (`DeviceMap::identical`), whose text is kept for the plan (`DeviceMapInput::yaml`, `generated_from_nodes`). **Not done:** the existing commands (`dyne-split-run --devices N` and the others) do not call it yet | `device_map.rs` |
| Section 7.2: the format of `device.yaml` and its defaults | Done. Unknown keys, wrong values, repeated ids and undeclared devices are `E_BAD_INPUT` with the place, the line and the reason | `device_map.rs`, `yaml.rs` |
| REQ-MAP-8: `resource.yaml` | Done: blanks filled and marked (`defaulted: […]`), canonical text, the same bytes from the same content, SHA-256, revision, observed state per device (alive, last heartbeat, position, zone) and per network (strength). Derived: effective bandwidth, direct pairs, bridging devices, hop count and path for every pair, path to the cloud | `resource.rs` |
| REQ-MAP-7, today's part: paths and two groups joined by a thin network | Done: every pair has its list of devices and of networks; pairs that cannot talk directly are never treated as direct; wireless networks share their bandwidth, wired ones give it to each pair (`DeviceGraph::loads`, `require_bandwidth` → `E_INFEASIBLE_BANDWIDTH`); unreachable devices → `E_TOPOLOGY_DISCONNECTED` | `device_graph.rs` |
| `dyne resource device.yaml -o resource.yaml` | Done as the library function `resource::write_resource_file` and the thin binary `dyne-resource`. A failure leaves no output file and prints one line of JSON | `resource.rs`, `bin/dyne-resource.rs` |

Tests: `crates/dyne-split/tests/device_map.rs` (11 tests), and unit tests in `yaml.rs` and `sha256.rs`.

### Not done, and why

- **The observed state is only kept, not produced.** Nothing sends heartbeats or polls `device.yaml` (stage 4 of
  the instructions; not in today's scope). `Resource::set_alive`, `heartbeat`, `set_observed_strength` and
  `set_observed_position` are the places such code will call.
- **"The default sharing model can be changed by a setting" (REQ-MAP-7, last line) is not there.** Wireless
  shared and wired per pair are fixed in `DeviceGraph::loads`.
- **Positions are not used here.** `pos` and `zone` are read, kept and passed on; the initial placement by
  position (REQ-MAP-4) is stage 2.
- **Measured against the maintainer's test cases: not yet.** They had not arrived when this was written.

## Area D status: the matcher, the partition plan, the exchange settings, the global component (dyne#561)

Written by an AI assistant (Claude Code), 2026-12-27. Agent C assembles `docs/STATUS_REPORT.md` from this file.

### 0. What decides a cut today (main 5371ce5, before this work)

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

### 1. Progress

(updated below as the items of the brief land)
