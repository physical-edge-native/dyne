# Mapping from the instructions to the code (issue #561)

Written by an AI assistant (Claude Code), 2026-12-27. Assembled by `docs/spec-2026-12-27/assemble.py` from the files `<area>-mapping.md` in `docs/spec-2026-12-27/`; edit those, not this file. It records which names in the code play the roles named in the maintainer's instructions of 2026-12-27, the choices the instructions leave to the implementation, and the points that differ from them.

## Area A (the device map): names, defaults and rules

Written by an AI assistant (Claude Code), 2026-12-27. Part of #561; agent C assembles `docs/SPEC_MAPPING.md`
from this file.

### Names

| In the instructions | In the code (`crates/dyne-split/src/`) | Note |
|---|---|---|
| `device.yaml` (the device map) | `device_map::DeviceMap`, with `NetworkDecl` and `DeviceDecl` | As written by the user; a blank is `None` |
| The device map given to a split, with its hash | `device_map::DeviceMapInput` | `yaml`, `device_yaml_sha256`, `generated_from_nodes` |
| `--nodes N`, `--parts NxMxK` as a shorthand | `DeviceMap::identical(n)`, `DeviceMapInput::from_nodes(n)` | See "The generated device map" |
| `resource.yaml` | `resource::Resource`, with `ResourceNetwork`, `ResourceDevice`, `Observed` | |
| `input.devices_sha256` | `Resource::sha256()` | SHA-256 of the canonical text |
| `DeviceGraph` | `device_graph::DeviceGraph`, with `GraphDevice`, `GraphNetwork`, `Route` | |
| Effective bandwidth | `ResourceNetwork::effective_bps()`, `GraphNetwork::effective_bps` | `bandwidth_bps × strength`, exact |
| Pairs that can talk directly | `DeviceGraph::direct(a, b)`, `direct_pairs()` | |
| Bridging devices | `DeviceGraph::bridges()` | |
| Hop count and path | `DeviceGraph::hops(a, b)`, `route(a, b)` | `Route { devices, networks }` |
| Path to the cloud | `DeviceGraph::cloud_of(a)`, `cloud_route(a)` | |
| Observed state, revision | `Observed`, `ResourceNetwork::observed_strength`, `Resource::revision` | |
| Load of a network, shared or per pair | `DeviceGraph::loads(transfers)`, `Transfer`, `NetworkLoad` | A `Transfer` is one direction of one interface |
| Errors | `error::SplitError` (agent C's) | `E_BAD_INPUT` locations read `devices[2].flops (line 17)`; `E_INFEASIBLE_BANDWIDTH` from `require_bandwidth` adds `interfaces` (all that cross the network) to the contract's `interface`, `network`, `required_bps`, `network_bps` |
| `dyne resource device.yaml -o resource.yaml` | `resource::write_resource_file`, binary `dyne-resource` | Own binary until the commands are unified |

**Existing types.** `dyne_split::Devices`, `Device` and `Link` (the cost model of `evaluate` and `check`) are kept
unchanged. `DeviceGraph::to_devices()` gives the same devices in that form: one `Device` per device in the same
order, one `Link` per pair that can talk directly. They were not extended in place, for two reasons: their numbers
are `f64`, and decisions must not depend on floating point; and a `Link` joins two devices, which cannot say that
several devices share one radio network's bandwidth. What the device map does not state is filled as follows:
`joules_per_op` 0, `power_w` none, `domain` 0, `loss` 0; `central` is `location: cloud`.
`placement::Placement` (positions, zones, one radio reach) is not replaced; the device map carries `pos` and `zone`
and the networks say who reaches whom.

**Numbers.** `rational::Rational` (agent B's) for everything that is compared. A coordinate can be negative, which
`Rational` cannot, so positions are `device_map::Signed { negative, abs }`.

### Defaults

Networks, from section 7.2 of the instructions (`resource::network_defaults`):

| Item | wired | wireless |
|---|---|---|
| `bandwidth_bps` | 100 000 000 | 1 000 000 |
| `strength` | 1 | 1 |
| `latency_s` | 0.001 | 0.005 |
| `energy_j_per_bit` | 1e-9 | 5e-8 |

Devices: `sensors` empty, `location` `site`, `pos` and `zone` none (from section 7.2), and per class
(`resource::class_defaults`; **these values are my proposal — the instructions leave them to this file**):

| `class` | `flops` | `memory_bytes` | `fpu` | `numeric` | Where the value comes from |
|---|---|---|---|---|---|
| `gpu` | 1e12 | 8 GiB (8 589 934 592) | true | `f32` | A round figure for a small graphics card: about a thousand times a microcontroller-class CPU core's sustained rate below; single precision is what such cards compute in |
| `cpu` | 1e10 | 4 GiB (4 294 967 296) | true | `f64` | A round figure for one desktop core with vector instructions; Dyne's built-in solvers compute in 64-bit floating point on a PC |
| `mcu` | 2e7 | 256 KiB (262 144) | false | `q15.16` | The values of the instructions' own example device (`mcu-0` in section 7.2) |

None of these is measured. They are orders of magnitude so that a map with blanks can be used; a user who cares
states the values. See question A-1.

### The format read and written

- **`device.yaml`.** The keys of section 7.2 and no others. Read: block and flow lists and mappings, plain and
  quoted texts, comments. Not read (an `E_BAD_INPUT` that names the line): tabs in the indentation, anchors,
  tags, block texts (`|`, `>`), several documents, a repeated key. Numbers are read exactly: `2000000`, `2e6`,
  `0.8`, `5.0e-8`, `4/5`.
- **Beyond section 7.2:** `numeric: f64` is accepted (question A-2); `version` may be left out and is then 1
  (question A-3); `class` is required, because the other defaults depend on it.
- **`resource.yaml`, canonical form.** Fixed key order. Networks and devices in increasing order of `id` (by
  bytes); the devices of a network and the sensors of a device likewise, without repeats. Numbers as a whole number,
  else an exact decimal if there is one (`0.005`, `0.00000005`), else a fraction (`1/3`). Texts plain when they
  start with a letter and hold only letters, digits, `-`, `_`, `.`; otherwise in double quotes. `null` for an absent
  value. One line per direct pair, per pair's path and per device's path to the cloud. So the same content gives
  the same bytes whatever the order, comments or spelling of numbers in `device.yaml`.
- **Marks of defaults:** each network and device has `defaulted: [names of the items that were blank]`.
- **Revision:** 1 when made from a `device.yaml`; plus one for each observed change of state (a device stops or
  returns, an observed strength or position changes). A heartbeat's time alone does not raise it.
- `Resource::parse` accepts only the canonical text: it writes what it read and compares the bytes, so a
  hand-edited derived fact is `E_BAD_INPUT`.

### Rules that decide ties (deterministic)

- **Index of a device or network** in `DeviceGraph`: its position in increasing order of `id`.
- **The recorded path between two devices** ("the one with the shortest transfer time", section 7.3): smallest
  transfer time per bit, which is the sum of `1 / effective bandwidth` over the networks crossed (the transfer
  time of any message is this times its size, so the choice does not depend on a size); then smallest summed
  latency; then fewest hops; then the list of device indices that comes first in dictionary order; then the same
  for the networks. The path from b to a is the path from a to b reversed (a < b).
- A consequence: two devices on one slow network can have a recorded path around it over faster networks.
  `direct(a, b)` still names their shared network.
- **Several shared networks** (`direct`): largest effective bandwidth, then smallest latency, then smallest index.
- **A network of effective bandwidth 0** (strength 0) carries nothing.
- **A device observed as not alive** keeps its index, has no edges and no paths.
- **The cloud device of a device** (`cloud_of`): smallest transfer time per bit, then latency, then hops, then
  index.
- **Load of a network:** every flow follows its recorded path and counts on each network it crosses. Wireless:
  the sum of all of them is held against the effective bandwidth. Wired: the sum per pair of devices (both
  directions together) is held against it.

### The generated device map (`--nodes N`)

`DeviceMap::identical(N)` is this text, which the plan records (`DeviceMapInput::yaml`):

```yaml
version: 1
networks:
  - id: wired-0
    kind: wired
    devices: [node-0000, node-0001]
devices:
  - id: node-0000
    class: cpu
  - id: node-0001
    class: cpu
```

Class `cpu` because the existing commands that take a number of devices run Dyne's 64-bit solvers on a PC. The ids
are padded to four digits so that their order by bytes is their order by number.

### Outside area A's files

- `crates/dyne-split/src/lib.rs`: the `pub mod` lines of `device_graph`, `device_map`, `resource`, `sha256`, `yaml`.
- `crates/dyne-split/Cargo.toml`: the `[[bin]]` entry of `dyne-resource`.
- Nothing was added to `rational.rs` or `error.rs`.
- `crates/dyne-split/src/sha256.rs` and `yaml.rs` are new and shared (the coupling graph's hash uses `sha256`).

## Area C (errors and ONNX): names and choices

### Errors (REQ-ERR-1, REQ-ERR-2) — area C

| In the instructions | In the code |
|---|---|
| The error type "with the same information" | `dyne_split::error::SplitError { code, message, details }` (`crates/dyne-split/src/error.rs`), `SplitResult<T>` |
| The codes of section 16 | `ErrorCode` (24 variants; `as_str()` gives `E_…`), one constructor per code on `SplitError` |
| The warnings `W_…` | `WarningCode`, `Warning` (same JSON form) |
| JSON on standard error, non-zero exit | `SplitError::to_json()`, `report()`, `exit()`; exit status `EXIT_FAILURE` = 1 |
| No partial output | `StagedDir` (a directory of outputs) and `write_file_atomic` (one file) |

Choices made here (the instructions name what `details` contains, not the key names):

| Code | Keys of `details` |
|---|---|
| `E_BAD_INPUT` | `location`, `reason` |
| `E_NO_DEVICE_MAP` | none (`{}`) |
| `E_NO_SENSOR_DEVICE` | `unit`, `sensor` |
| `E_UNSUPPORTED_OP` | `ops`: a list, sorted by `op`, of `{ "op", "count", "first_node", "first_node_index" }` |
| `E_UNSUPPORTED_OPSET` | `version`, `supported`: `{ "min", "max" }` |
| `E_UNSUPPORTED_DTYPE` | `dtype`, `location` |
| `E_DYNAMIC_SHAPE` | `input` |
| `E_CONSTRAINT_TOO_LARGE` | `group`, `required_bytes`, `largest_device_bytes` |
| `E_PINNED_CONFLICT` | `units` (list), `devices` (list) |
| `E_INFEASIBLE_MEMORY` | `required_bytes`, `available_bytes` |
| `E_INFEASIBLE_COMPUTE` | `device`, `required_s`, `deadline_s` |
| `E_INFEASIBLE_LATENCY` | `edge`: `[src, dst]`, `timescale_s`, `latency_s` |
| `E_INFEASIBLE_BANDWIDTH` | `interface`, `network`, `required_bps`, `network_bps` |
| `E_TOPOLOGY_DISCONNECTED` | `components`: a list of lists of device ids |
| `E_GLOBAL_WITHOUT_COARSE` | `field` |
| `E_UNSTABLE` | `condition`, `actual`, `limit` |
| `E_STABILITY_UNVERIFIED` | `reason` |
| `E_RECEPTIVE_FIELD` | `reach`, `required` |
| `E_INTERFACE_MISMATCH` | `expected`, `actual` |
| `E_NO_FALLBACK` | `device`, `reason` |
| `E_MODE_UNSUPPORTED` | `mode`, `reason` |
| `E_PLAN_VERSION` | `version` |
| `E_PLAN_INVALID` | `rule`, `location`, `reason` |
| `E_INFEASIBLE_POWER` | `required_w`, `limit_w` |

- **Canonical JSON of an error.** The top-level keys are always `code`, `message`, `details` in that order; keys
  inside `details` are sorted by bytes; no white space; one line. Quantities that are not whole numbers are strings
  with exact text (for example `"1/4"`), never floating-point numbers.
- **`first_node_index`** is added to what section 16 lists for `E_UNSUPPORTED_OP`: an ONNX node may have no name,
  and then `first_node` is the empty string; the index (the count of nodes before it in the graph) still identifies
  the node.
- **An operator outside the default ONNX domain** is written `domain::Op` and is always unsupported.
- **Exit status.** The instructions ask for a non-zero status; the new commands use 1.
- **`StagedDir::commit` into an existing directory** replaces the entries of the same names one by one and keeps
  the others. Every output is complete before the first one appears, but the replacement of several files is not
  one atomic step. Into a new directory it is one rename.

### ONNX operators (REQ-IN-5, today's part) — area C

| In the instructions | In the code |
|---|---|
| Stop on unsupported operators, listing all of them | `dyne_split::onnx_ops::check_supported`, `Coverage::require_supported` (`crates/dyne-split/src/onnx_ops.rs`) |
| The list of supported operators | `onnx_ops::SUPPORTED_OPS` (Rust; the one that decides) |
| `dyne onnx-coverage <model.onnx>` (REQ-IN-1, not in today's scope) | its core exists as the command `dyne-onnx-ops MODEL.onnx` (one line per operator: name, count, supported or not) |

- **Route chosen (INV-6).** The importer that converts an ONNX file to Dyne's model file is still the Python script
  `scripts/onnx_import.py`. The decision "is every operator supported?" moved to Rust: a reader of the ONNX file's
  node list, written by hand (Protocol Buffers wire format, a few field numbers), with no new dependency. The
  script, run as a command, calls `dyne-onnx-ops` first and passes its JSON and exit status through unchanged;
  `scripts/dyne_split_onnx.py` does the same. The reader seeks past the weights, so its memory does not grow with
  the model.
- **What remains in Python, differing from INV-6.** The conversion itself (folding of input normalisation, layer
  extraction) and its refusals of supported operators in unsupported positions are still Python and still plain
  text with exit status 2. `onnx_import.convert()` called as a library still raises its own error for unsupported
  operators (existing callers and checks depend on it). The script's own operator list is checked against the Rust
  list in `scripts/onnx_unsupported_check.py` (CI step 90). Moving the importer to Rust belongs to stage 5.
- **Changed behaviour of an existing command.** `scripts/onnx_import.py model.onnx` on a model with unsupported
  operators: before, Japanese text and exit status 2; now the JSON line and exit status 1. It also needs the Rust
  tool (built with cargo if missing). The output file is now written under a temporary name and renamed.
