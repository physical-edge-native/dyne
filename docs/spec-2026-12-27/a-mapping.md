# Area A (the device map): names, defaults and rules

Written by an AI assistant (Claude Code), 2026-12-27. Part of #561; agent C assembles `docs/SPEC_MAPPING.md`
from this file.

## Names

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

## Defaults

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

## The format read and written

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

## Rules that decide ties (deterministic)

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

## The generated device map (`--nodes N`)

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

## The existing commands and the device map

Decided by the coordinating agent for today; question A-7 stays open for the maintainer.

- **`--devices VALUE`** in `dyne-split-run`, `dyne-split-plan` and `dyne-split-compare --predict`: a whole number is
  the shorthand that generates the device map of that many identical devices on one wired network; anything else
  is the path of a `device.yaml` (`DeviceMapInput::from_arg`). A device map that cannot be read or is wrong is the
  JSON error on the standard error output, exit status 1.
- **`dyne-split-run`**: without `--devices`, `E_NO_DEVICE_MAP`. With the shorthand it prints what it printed before
  (the placeholder figures of its cost model are kept, so `crates/dyne-split/examples/dyne_split_run.txt` is
  unchanged). With a `device.yaml`, the cost model's devices and links are `DeviceGraph::to_devices()`. New:
  `--split match` calls `matching::match_split` and `plan::build_plan` on the network's graph (`entries::mlp`) and
  runs the matched split with the bit-exact check; it is the default when `--devices` is a `device.yaml` (with the
  shorthand the default stays `all`, the four fixed forms; question A-11). `--from-graph FILE.dcg` (REQ-IR-6) takes
  a coupling graph file in place of a network: it still needs a device map, is matched and planned, and is not run
  (a graph file carries no arithmetic). `dyne-split-plan` and `dyne-split-compare` have no `--from-graph`: they
  need the model itself (the boards' configurations, the cost table). `--out DIR` writes `device.yaml` (given or generated), `resource.yaml`,
  and for `match` `plan.json` and the parts' descriptions, all or nothing (`error::StagedDir`).
- **`dyne-split-plan`**: the number of devices in `--split` (`rect:PXxPY`, `rows:N`, `greedy:N`, a list of speeds)
  is the same shorthand when `--devices` is not given, and must agree with the device map when it is. `DIR` gets
  `device.yaml` and `resource.yaml` next to the boards' files. `--split best` takes the cost model's devices from a
  written device map. The boards' files and checksums of every existing invocation are unchanged.
- **Where the generated device map is recorded:** as the file `device.yaml` in the output directory, whose SHA-256
  is the plan's `input.device_yaml_sha256` (the plan itself has no field for the text).
- **`dyne-sim`** (`--nodes N`, default 16) and **`dyne-native-flow3d`** (`--parts NxMxK`): the number is the
  shorthand. Both take `--devices device.yaml` (or the whole number), which must give the same number of devices
  (`DeviceMapInput::for_count`), and `--device-map-out FILE`, which writes the device map of the run, given or
  generated. Both use only the number of devices: `dyne-sim` simulates its own network from its options, and
  `dyne-native-flow3d` runs the regions on the PC's threads. Their printed results are unchanged.
  `dyne-native-wave2d` and `dyne-native-wave3d` take no number of devices (they study fixed lists of splits).
- **`dyne-split-compare` without `--predict`** takes no device map: it is a fixed study of built-in cases on
  built-in device sets, and its table is compared byte for byte in the regression check.

## Outside area A's files

- `crates/dyne-split/src/lib.rs`: the `pub mod` lines of `device_graph`, `device_map`, `resource`, `sha256`, `yaml`.
- `crates/dyne-split/Cargo.toml`: the `[[bin]]` entry of `dyne-resource`.
- `crates/dyne-split/src/bin/dyne-split-run.rs`, `dyne-split-plan.rs`, `dyne-split-compare.rs`, `crates/dyne-sim/src/main.rs`, `crates/dyne-native/src/bin/dyne-native-flow3d.rs`: the device map (assigned to area A by the coordinating agent).
- Nothing was added to `rational.rs` or `error.rs`.
- `crates/dyne-split/src/sha256.rs` and `yaml.rs` are new and shared (the coupling graph's hash uses `sha256`).
