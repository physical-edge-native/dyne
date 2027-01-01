# What a structure-aware split is measured on, against the baseline partitioners

> **Goal labels retired (2026-12-27, #567).** The goals G1 to G7 of #205 were retired; this work now belongs to stage 1 of the dyne-split rework (#561: the criteria of a split). The text below is unchanged.

- Date: 2026-12-18
- Issues: #472 (structure-aware splitting), #475 (baselines of today's set-ups); context #332 (the maintainer's
  intent: the split follows the model's structure; general graph partitioners are the baseline, kept minimal)
- Status: design, written **before** further comparisons, as the coordinator asked (2026-12-18). The measures follow
  gal's shared definitions (`docs/design/2026-12-11-effect-study-definitions.md` on gal `ae8be98`, decided in
  gal#18). The thresholds of the hypotheses were decided by the coordinator on 2026-12-18 (#483; level 1 under
  pena-meta `decisions/2026-12-13-coordinator-decides-except-spending.md`); the maintainer can overrule them.
- Written by an AI assistant (Claude Code).

## Question

When a split follows the model's structure (grid blocks for a field, limbs for a body, layer rows or layer groups for
a network), what does it do better or worse than a general partitioner (greedy, multilevel) on the same devices,
**besides bytes and memory**? The first examples (split_ladder #470, split_from_structure #480) already show cases
where the structure-aware split sends **more** bytes, takes **longer** by the cost model, or **breaks** a board's
memory. The comparison has to say where structure helps, if anywhere, with measures fixed before looking.

## What is compared

- **Set-ups**: for one problem and one set of devices, the structure-aware splits the model suggests
  (`dyne_split::structure`, `build::mlp_rows`, grid rectangles) and the baseline: `partition::greedy` and
  `partition::multilevel` with the same device count and, on boards, the same neighbour limit (`board::MAX_LINKS`).
- **Problems**: a field (2D heat and waves), a body (a joint tree from MJCF), a dense network (from `.dynm`). The
  same problem, devices and seeds for every set-up (gal section 1, items 1, 2, 4).
- **What is not compared**: quality. Every split computes the same bits as the unsplit run (dyne's check), so gal's Q
  is equal by construction and is a validity condition here, not a measure (below). Training (T) does not arise:
  splitting does not change a trained model.

## Validity conditions (gal section 3)

A result counts only if all hold:

1. **Bit-exact**: every split's output equals the one-device run bit for bit (`Outcome::bit_exact`), also under the
   network faults of R below. A split that is not bit-exact is a failure of dyne, reported as such, not a data point.
2. **Counts reproduced by two methods**: bytes per step from the cost model (`evaluate`) equal the bytes the executor
   sent (`Outcome::traffic_matches_model`), and repeated runs give identical output.
3. Every seed reported; none dropped.

## Measures

gal's identifiers where they apply; **counted** measures are exact and need no rule; **measured** ones are from the
simulator with seeded faults and use gal's rule for "differ" (at least 5 seeds, per-seed ranges that do not overlap;
otherwise "no difference shown").

| Id | Measure | Unit | How | Kind |
|---|---|---|---|---|
| C | Computation per step in three columns: total / central device (if any) / the largest edge device; memory of the largest edge device | operations, bytes | cost model from the problem's vertex figures | counted |
| D | Data sent per step: total, the most loaded link, the most loaded cut; raw data crossing an owner's domain | bytes per step | cost model, cross-checked by the executor's traffic | counted |
| L | Delay of one step: the longest chain of cross-device dependencies a value passes through in one step of the problem (for a layered network: device boundaries crossed from input to output) | simulation steps | counted from the split and the graph; milliseconds only as a marked **upper-bound estimate** from C and a stated device rate | counted |
| N | **Neighbours per device** (largest), and whether every device stays within the boards' limit of 4 | count; yes/no | `board::most_neighbours` | counted |
| F | **Fits the boards' solver interface**: values per link ≤ 170 (`MAX_LINK_VALUES`), vertices per board ≤ the build's limit (`MAX_OWN` / `MAX_OWN_NETWORK`), configuration ≤ 4096 B (`MAX_CONFIG_BYTES`) | yes/no per limit; the configuration's bytes | `board::board_configs` / `mlp_board_configs` refusals and sizes | counted |
| S | **Configuration size**: bytes of the boards' configurations (a regular shape is described by runs, an irregular one vertex by vertex) | bytes per board, largest and total | the written configurations | counted |
| R | Robustness under network faults: steps and resends to finish under message loss 0–30 %, extra delay 0–2 steps with jitter, and one device stopping and coming back; bit-exactness must hold throughout (validity 1) | steps to finish, resends | `split_and_run` with `Options::network` and the leave-and-rejoin schedule, 5 seeds | measured |
| K | **Reach of one device stopping**: the share of the problem's outputs (a network's outputs, a body's joints, a field's points) whose next value waits on that device, for the worst device | share | counted from the graph and the split | counted |
| G | GPU use of a part placed on a GPU-class device: operations and bytes moved, time only as a roofline lower bound | operations, bytes; time bound | from C and D | bound |
| E | Energy per step | joules | only with dyne's ESP32 measurement (#247) for ESP32-class devices; for others, a limit (gal section 5) | estimate |

### Placement and physics measures (added 2026-12-22, issue #486)

These measures come from the devices' placement (#493, #501) and the physics of couplings (design record
`docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`, #507). They are added with gal's identifiers left
free, and each names where dyne computes it.

| Id | Measure | Unit | How | Kind |
|---|---|---|---|---|
| H | **Radio hops**: the most hops between two devices that exchange values, and the mean hops per byte | hops | `placement::radio_cost` over the reach graph (`Placement::hops`); a placeholder reach until #247 | counted |
| DH | **Distance-weighted traffic**: bytes × hops per step (each hop sends the bytes again) | byte-hops per step | `placement::radio_cost` | counted |
| M | **Regions moved from their place**: the share of the problem's points on a device other than the nearest one in their zone | share | `Placement::assign` compared with the split | counted |
| W | **Bytes across zero-coupling walls**: expected 0 for a split whose cut lies on an insulating wall | bytes per step | `Problem::set_couplings` and `evaluate`; `heat2d_k::run_split` | counted |
| A | **Delay allowed against delay used, per coupling**: the exchange interval of each slow face against `⌊1 / (2 r)⌋`, and whether any face exceeds it | steps | `heat2d_k::HeatK::intervals` (an explicit uniform interval beyond it is refused) | counted |
| SM | **Stability margin of the slower exchange**: the largest `k · r` over slow faces, against 1/2 | number | `heat2d_k::HeatK::intervals` | counted |
| X | **Slower exchange against every step**: values sent per step, the largest error against the every-step run with its bound estimate, and the total heat's relative drift | values per step; error; drift | example `slow_exchange` (CI step 70) | counted on a fixed run |

**First values, from runs already pinned in CI:**
- **H and DH**, G1's three-way table (#494, CI step 66), with 16 devices and a 3 m reach:
  - the split by walls and places: at most 1 hop, 690 840 byte-hops per step;
  - multilevel: at most 3 hops, 1 188 488 byte-hops per step.
- **W**: an 8 × 4 grid with an insulating wall: 0 bytes across the wall, against 64 bytes for a cut one column away
  (`dyne-split` test `coupling`, CT-H1).
- **A, SM and X** (CI step 70):
  - with per-face intervals, a strong wall (r = 0.2) is held at most 2 steps (k·r = 0.4) and a weak one (r = 0.01)
    the requested 8 (k·r = 0.08);
  - the conservative exchange drifts below 1e-12 in every run;
  - a uniform interval with k·r > 1/2 is refused, naming the face.

**The comparison on heat with walls** (2026-12-23, #486, example `walls_comparison`, CI step 73). Hypotheses PP-H1 to
PP-H4 and the 25 % threshold were written on #486 before the run and agreed by the coordinator. The room has 32 × 16
cells, an insulating wall and a weak wall (r = 0.01), and 16 devices with a 3 m reach (a placeholder).
- **Placement and physics** (cells to the nearest device in their zone): 2048 B and 2048 byte-hops per step, at most
  1 hop, M = 0, W = 0. Per-face intervals (k = 8) save 59.7 % of the values over all faces, counting what an
  every-step exchange across the insulating wall would send, and 54.7 % without those faces.
- **Multilevel** (at most 4 neighbours, on the grid graph with couplings): 3056 B and 4704 byte-hops per step, at
  most 3 hops, M = 0.834, W = 0. It saves 41.2 % and 36.3 %.
- **All central**: 128 B and 128 byte-hops per step. That is the least radio traffic of the three; this is a loss
  for both splits, recorded with the same weight.
- PP-H1 to PP-H4 held. In both splits k·r is at most 0.40, and every run equals its same-schedule single run bit for
  bit. W = 0 holds for both splits because the solver drops faces of zero coupling (#508); the hypothesis does not
  separate them.

Not reported, with the reason: Q (equal by construction, a validity condition), T (no training), P (no agreed prices;
pena-meta 2026-12-11 item 3), B (perception only).

## Hypotheses

Each with its refuting outcome, reported with the same weight. Thresholds decided by the coordinator on 2026-12-18
(#483), before any run; the maintainer can overrule them:

- *a* = 3/4 of the cases compared (all of them when fewer than 4 cases are compared);
- *b* = 0.25 of the outputs, absolute, for the worst device;
- *c* = 1.0.

- **H1 (fit)**: on boards, a structure-aware split stays within N and F at least as often as the baseline over the
  problems compared. Refuted if the baseline fits in more cases. (First evidence against it: split_from_structure,
  where the network's structural splits break memory on 3 boards and greedy fits.)
- **H2 (delay)**: the structure-aware split's L is at most the baseline's in at least *a* (3/4) of the cases. Refuted
  otherwise.
- **H3 (reach)**: the structure-aware split's K is smaller than the baseline's by at least *b* (0.25 of the outputs,
  absolute, for the worst device; one limb stopping stops one limb). Refuted if not.
- **H4 (configuration)**: S of a regular structural split is at most *c* (1.0) times the baseline's, that is not
  larger. Refuted if larger.
- **Bytes (D)**: no hypothesis; reported. The first examples show the baseline sending fewer bytes in several cases.

## How it is used

- #472's next steps and #475's baselines report these measures, in one table per comparison with every set-up, each
  number marked counted, measured, bound or estimate (gal section 4).
- New counted measures L, N, F, S, K go into `dyne_split` as functions next to `evaluate`, with tests, before the
  comparison runs; R reuses `netrun` and the leave-and-rejoin schedule.

## Alternatives considered

- **Bytes and time only** (what the examples print now): too narrow; it hides what structure is meant to give
  (fixed delay pattern, fit to the boards, small reach of a fault) and makes the baseline look better than it may be
  on those.
- **A single score** combining the measures: rejected, as in gal: no claim that one set-up is better overall.
