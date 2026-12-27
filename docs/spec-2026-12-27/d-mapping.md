# Area D (the matcher, the plan, the exchange settings, the global component): names and rules

Written by an AI assistant (Claude Code), 2026-12-27. Part of #561; agent C assembles `docs/SPEC_MAPPING.md` from
this file.

## Names

| In the instructions | In the code (`crates/dyne-split/src/`) | Note |
|---|---|---|
| What the model asks for (REQ-MATCH-1) | `matching::Demand` (`DemandUnit`, `DemandEdge`, `DemandField`), `Demand::from_graph(&CouplingGraph)` | A flat copy of the coupling graph with fields numbered by position. The matcher takes nothing else from the model (INV-1) |
| What the devices offer (REQ-MATCH-2) | `matching::Supply` (`SupplyDevice`, `SupplyNetwork`, `SupplyPath`), `Supply::from_device_graph(&DeviceGraph)` | Speeds and bandwidths as whole operations and bits per second, latencies as whole nanoseconds, each rounded down |
| Matching (REQ-MATCH-3) | `matching::match_split(&Demand, &Supply, &Settings) -> Matching` | |
| Settings (`parts = all | auto`, the memory share) | `matching::Settings`, `matching::Parts` | `Settings::canonical()` is hashed into `input.config_sha256` |
| `Part` | `matching::PartInfo`, `plan::PlanPart` | Parts are numbered in the order of their devices in the device map |
| `Interface` | `matching::InterfaceInfo` (with one `Direction` per way), `plan::PlanInterface` | One interface per pair of parts, lower part first; numbered by that pair |
| `exchange` | `plan::Exchange`, `plan::PerStep`, `plan::Flow` | |
| `PartitionPlan`, `plan.json` | `plan::PartitionPlan`, `to_json()`; `plan::build_plan`; `plan::partition_graph`, `plan::partition_instance` | |
| `GlobalComponent` | `plan::PlanGlobal` (in the plan), `global::solve_plan` (running) | |
| The runtime's exchange | `exec::ExchangeTable`, `exec::Flow`, `exec::run_table`, `threads::run_threads_table`, `exec::Measured` | `PartitionPlan::exchange_table(&Demand)` reads it from the plan |
| `dyne verify` (the exchange part) | `plan::PartitionPlan::verify(&Demand)` | `E_PLAN_INVALID`, `E_PLAN_VERSION` |
| Errors | `error::SplitError` (agent C's) through its constructors | |

**Existing types.** `Problem`, `Vertex`, `Devices`, `Split`, `evaluate`, `check` and the partitioners of
`partition.rs` are unchanged and still used by the existing entries and tests. The matcher does not reuse `evaluate`
because its numbers are `f64` and a link there joins two devices (a shared wireless network cannot be said).
`Demand::problem()` gives the `Problem` the executors run. `ExchangeTable::from_split` is what `exec::run` and
`threads::run_threads` had fixed in code.

## The objective (REQ-SP-7, exact mode), as computed

For an assignment of units to devices, all in integers:

- `compute_i` = the sum of the units' `compute` on device `i`, divided by the device's `flops`, in attoseconds,
  rounded down.
- An interface is a pair of devices that exchange. Its bytes are both directions together; a unit's value counts
  once per receiving device, with the largest `bytes` among its cut edges to that device.
- Transfer time of an interface on one network = `bytes * 8 / effective bandwidth`, in attoseconds, rounded down.
  A device pays, for each of its interfaces, every **wired** network on the interface's path; and, once for each
  **wireless** network that any of its interfaces passes, the transfer time of **all** traffic on that network
  (the devices of a wireless network share it: REQ-MAP-7).
- Latency of an interface = the sum of the latencies of the networks on its path; a device pays the largest among
  its interfaces.
- `T` = the largest `compute_i + transfer_i + latency_i` over the devices that have units.

Order of preference: smaller `T`; then the smaller sum of `strength * bytes` over the cut edges (64.64 fixed point,
each strength rounded down); then fewer bytes per step between devices; then **the deterministic rule: the
assignment that is smaller when read as the list of device numbers in unit order** (so with identical devices the
lowest-numbered units go to the first device).

Hard rules checked for every candidate: every used device gets a unit (`parts = all`); units joined by a constraint
edge, a raw-data edge or a group stay together; pins and sensors; memory of the units plus the copies of received
values within 9/10 of the device's memory; a path exists between devices that exchange; the bits per second through
a wireless network (bytes * 8 * step rate / period) fit its effective bandwidth.

`parts = auto`: for `k` = 1 to 8, then `k` growing by half each time, then all devices, the `k` fastest devices
(lower number first among equals) are tried with all of them used; the best objective wins, fewer devices on ties. Unused devices get a decision entry.

## The search

Exact for small inputs, a deterministic heuristic otherwise. No random numbers (`seed` is `null`).

1. Units that may not be separated are merged into blocks, numbered by their first unit.
2. Orders of the blocks: by unit number; by each coordinate when every unit has a position; by the difference of
   hop distances to pairs of far-apart blocks (up to four landmarks found by farthest-point search; on a grid these
   differences are the axes).
3. Candidates: every assignment when there are at most `Settings::exhaustive_limit` (20 000) of them; consecutive
   runs along each order and its reverse, one run per device, devices in the order of a chain that follows the
   networks (and in map order), with every choice of run ends when there are at most that many and runs sized to the
   devices' speeds otherwise; recursive halving (the device chain is cut where the path between neighbours is the
   most expensive, nearest the middle on ties; the blocks are cut along the order that sends the fewest bytes across,
   in proportion to the halves' speeds).
4. The three best candidates are improved by moving one block to a neighbouring device while the objective gets
   strictly smaller (at most `Settings::refine_limit` evaluations, and at most 3 * 10^8 edge visits in all).
5. The best candidate wins; the next three are recorded as `alternatives` with the reason.

## Exchange settings (REQ-EXC-1)

| Setting | Rule |
|---|---|
| `halo_width` | Per direction: over the units sent, the largest of (the smallest `span` among the unit's cut edges into the other part). The interface's value is the larger direction. `span` comes from the template's stencil (agent B) |
| `period_steps` | A unit's interval = step rate / its rate (must be whole; the step rate is the fastest unit's). An edge needs an exchange every `max(interval(src), interval(dst))` steps; a direction takes the greatest common divisor over its edges (1 if it has both faster-to-slower and slower-to-faster edges); the interface takes the greatest common divisor of its directions |
| phase (not in the plan; derived by the runtime from the graph) | A unit is updated in the last step of each of its intervals. A direction whose edges go from a faster to a slower unit is exchanged in the last step of the period, any other in the first |
| `per_step` | 1; for a field with `solve = iterative`: `{"kind":"until_converged","tolerance":"1/1000000","max_exchanges":10000}` (`PlanOptions`) |
| `direction` | `both`, `a_to_b` or `b_to_a`, by which directions have cut edges |
| `bytes` | Bytes of one exchange in one direction (the larger direction); `exchange.bytes_a_to_b` and `bytes_b_to_a` give both |
| `variables` | Flux interface: the cut faces (pairs of units joined by a cut flux edge, counted once). Otherwise: the values exchanged, both directions |
| `rate_hz` | The fastest update rate among the units on the interface |
| `power_w` | `bytes (both directions) * 8 * step rate / period * sum of the path's joules per bit`, exact |
| `networks[].load_bps` | Both directions of every interface on the network, plus the global component's summaries and corrections once per step; rounded up to a whole number |

## The global component (REQ-SP-4, REQ-GL-1)

Placed when a field with reach `Global` has units in two or more parts. Device: among the devices that are alive and
reach every part, the smallest worst path cost for one summary (transfer time plus latency), then the fastest, then
the lowest number. `E_GLOBAL_WITHOUT_COARSE` when `PlanOptions::allow_global` is false, when no device reaches every
part, or (at run time) when the coarse problem is singular. Summary: two numbers per part and iteration (the sum of
the part's residuals, their largest magnitude). Coarse problem: one unknown per part. Correction: the coarse vector to
every part. `guarantees.equivalence` is `{"kind":"tolerance","value":…}` when a global component is placed, because
the corrected iteration reaches the single-device solution within the tolerance, not bit for bit; without the
correction the split iteration is bit-exact against the single-device Jacobi iteration (tested).

## Reasons (REQ-SP-8)

One decision for the whole plan (the objective's value, the slowest device's three terms, whether the split would be
the same on identical devices on one wired network and without memory limits), one per interface, one per flux
interface (REQ-SP-3), one per one-way pair of fields (REQ-SP-9), one for the global component (REQ-SP-4), one for
unused devices, and `W_STRONG_CUT` when a cut edge is at least twice the mean strength of all edges.
`source`: `equation` always; `coefficient` when a cut edge's coefficient factor is at least twice or at most half
the mean factor; `device` and `capacity` when matching again without the device differences (the same number of
identical devices on one wired network) or without memory limits gives another split. `geometry` is not set yet.
`evidence` is a list of `{"name", "value"}` with exact values as text.

## `E_CONSTRAINT_TOO_LARGE` for units joined without a group

`details.group` is a number in agent C's error type. For units joined by constraint or raw-data edges without a
`group`, it is the number of the first unit of the set.
