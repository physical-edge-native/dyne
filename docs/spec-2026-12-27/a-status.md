# Area A (the device map): status

Written by an AI assistant (Claude Code), 2026-12-27. Part of #561; agent C assembles `docs/STATUS_REPORT.md`
from this file.

## What was there before (question 4 of section 0.3 of the instructions)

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

## What is in now

| Requirement | State | Where |
|---|---|---|
| REQ-MAP-1: the device map is required | Library: done. `DeviceMapInput::resolve(device_yaml, nodes)` stops with `E_NO_DEVICE_MAP` when neither is given; a number of devices only generates a device map (`DeviceMap::identical`), whose text is kept for the plan (`DeviceMapInput::yaml`, `generated_from_nodes`). The commands `dyne-split-run`, `dyne-split-plan` and `dyne-split-compare --predict` take `--devices device.yaml` or the number as shorthand (see a-mapping.md). **Not done:** `dyne-split-plan --split best` without `--devices` still assumes 4 devices (question A-10); `dyne-sim --nodes` and `dyne-native-flow3d --parts` generate and can write the device map but use only its number of devices | `device_map.rs` |
| Section 7.2: the format of `device.yaml` and its defaults | Done. Unknown keys, wrong values, repeated ids and undeclared devices are `E_BAD_INPUT` with the place, the line and the reason | `device_map.rs`, `yaml.rs` |
| REQ-MAP-8: `resource.yaml` | Done: blanks filled and marked (`defaulted: […]`), canonical text, the same bytes from the same content, SHA-256, revision, observed state per device (alive, last heartbeat, position, zone) and per network (strength). Derived: effective bandwidth, direct pairs, bridging devices, hop count and path for every pair, path to the cloud | `resource.rs` |
| REQ-MAP-7, today's part: paths and two groups joined by a thin network | Done: every pair has its list of devices and of networks; pairs that cannot talk directly are never treated as direct; wireless networks share their bandwidth, wired ones give it to each pair (`DeviceGraph::loads`, `require_bandwidth` → `E_INFEASIBLE_BANDWIDTH`); unreachable devices → `E_TOPOLOGY_DISCONNECTED` | `device_graph.rs` |
| `dyne resource device.yaml -o resource.yaml` | Done as the library function `resource::write_resource_file` and the thin binary `dyne-resource`. A failure leaves no output file and prints one line of JSON | `resource.rs`, `bin/dyne-resource.rs` |

Tests: `crates/dyne-split/tests/device_map.rs` (11 tests), `tests/commands.rs` (9 tests of the commands), and unit tests in `yaml.rs` and `sha256.rs`.

## Not done, and why

- **The observed state is only kept, not produced.** Nothing sends heartbeats or polls `device.yaml` (stage 4 of
  the instructions; not in today's scope). `Resource::set_alive`, `heartbeat`, `set_observed_strength` and
  `set_observed_position` are the places such code will call.
- **"The default sharing model can be changed by a setting" (REQ-MAP-7, last line) is not there.** Wireless
  shared and wired per pair are fixed in `DeviceGraph::loads`.
- **Positions are not used here.** `pos` and `zone` are read, kept and passed on; the initial placement by
  position (REQ-MAP-4) is stage 2.
- **Measured against the maintainer's test cases: not yet.** They had not arrived when this was written.
