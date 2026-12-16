# Structure-aware and general partitioners on Dyne's cases (issue #355)

*Research notes, 2026-12-14 (the cost model's choice added the same day, issue #357). Written by an AI assistant
(Claude Code, dyne's session). The table is the output of
`cargo run --release -p dyne-split --bin dyne-split-compare`; CI step 46 checks that the tool still prints exactly
this table.*

## What is compared

`dyne-split` has two kinds of partitioner (`crates/dyne-split/src/partition.rs`):
- **Structure-aware** ones use the shape of the problem:
  - `rectangles`, with the block counts of `best_rectangles` (equal devices only);
  - strips of grid rows sized to each device's speed with `weighted_runs`;
  - `mlp_rows`, which splits every layer's rows of a network into consecutive blocks.
- **General:** `greedy`, which grows one region per device from a seed and then moves border vertices while that
  lowers the cut, without exceeding a 5% imbalance.
- **Chosen by the cost model** (added in issue #357): `best_grid_split` evaluates the structured grid shapes and
  keeps the one with the shortest step. Those shapes are every factorisation into equal blocks when the devices are
  equal, and strips sized to the speeds across each axis.
- **Worst case:** a scattered split (vertex `v` on device `(7919·v) mod n`), as a reference point.

Every split is scored with `dyne_split::evaluate`, the cost model of the library:
- **bytes/step:** bytes sent between devices per step;
- **step (ms):** the slowest device's compute time plus its receive time. The receive time is the sum, over its
  incoming links, of the latency plus bytes over the link speed, as if one radio took the messages one after
  another;
- **max load / ideal:** the busiest device's compute time over its share if the work were spread exactly by speed;
- **J/step:** compute energy plus sending energy per step;
- **max neighbours:** the most devices one device exchanges with. `node-esp32` allows at most 4.

**The device and link figures are placeholders, the same for every row:**
- devices: 10^7 operations per second and 10^-9 J per operation;
- links: 10^6 bytes per second, 1 ms latency, no loss and 10^-7 J per bit.

They are not measurements of the ESP32 boards; issue #247 measures the energy. So compare rows within one case, not
the absolute numbers. A grid point costs 10 operations, keeps 16 bytes and sends 8. Heat and waves share this
graph, the 5-point stencil, and differ only in operations per point.

## Table

| case | devices | partitioner | bytes/step | step (ms) | max load / ideal | J/step | max neighbours |
|---|---|---|---:|---:|---:|---:|---:|
| grid 41x41 | 2 equal | rectangles 1x2 | 656 | 2.189 | 1.024 | 5.416e-4 | 1 |
| grid 41x41 | 2 equal | strips (weighted runs) | 656 | 2.189 | 1.024 | 5.416e-4 | 1 |
| grid 41x41 | 2 equal | greedy | 656 | 2.169 | 1.001 | 5.416e-4 | 1 |
| grid 41x41 | 2 equal | best by cost model: strips (rectangles 1x2) | 656 | 2.189 | 1.024 | 5.416e-4 | 1 |
| grid 41x41 | 2 equal | scattered | 13448 | 8.568 | 1.001 | 1.078e-2 | 1 |
| grid 41x41 | 4 equal | rectangles 2x2 | 1312 | 2.777 | 1.049 | 1.066e-3 | 2 |
| grid 41x41 | 4 equal | strips (weighted runs) | 1968 | 3.066 | 1.073 | 1.591e-3 | 2 |
| grid 41x41 | 4 equal | greedy | 1968 | 3.077 | 1.002 | 1.591e-3 | 2 |
| grid 41x41 | 4 equal | best by cost model: rectangles 2x2 | 1312 | 2.777 | 1.049 | 1.066e-3 | 2 |
| grid 41x41 | 4 equal | scattered | 26880 | 9.141 | 1.002 | 2.152e-2 | 2 |
| grid 41x41 | 6 equal | rectangles 2x3 | 1968 | 3.742 | 1.049 | 1.591e-3 | 3 |
| grid 41x41 | 6 equal | strips (weighted runs) | 3280 | 2.943 | 1.024 | 2.641e-3 | 2 |
| grid 41x41 | 6 equal | greedy | 3280 | 2.937 | 1.003 | 2.641e-3 | 2 |
| grid 41x41 | 6 equal | best by cost model: strips (rectangles 1x6) | 3280 | 2.943 | 1.024 | 2.641e-3 | 2 |
| grid 41x41 | 6 equal | scattered | 26880 | 6.761 | 1.003 | 2.152e-2 | 2 |
| grid 41x41 | 9 equal | rectangles 3x3 | 2624 | 4.644 | 1.049 | 2.116e-3 | 4 |
| grid 41x41 | 9 equal | strips (weighted runs) | 5248 | 2.861 | 1.098 | 4.215e-3 | 2 |
| grid 41x41 | 9 equal | greedy | 5248 | 2.843 | 1.001 | 4.215e-3 | 2 |
| grid 41x41 | 9 equal | best by cost model: strips (rectangles 1x9) | 5248 | 2.861 | 1.098 | 4.215e-3 | 2 |
| grid 41x41 | 9 equal | scattered | 52480 | 10.027 | 1.001 | 4.200e-2 | 4 |
| grid 41x41 | 3:1:1:2 | strips (weighted runs) | 1968 | 2.902 | 1.024 | 1.591e-3 | 2 |
| grid 41x41 | 3:1:1:2 | greedy | 1968 | 2.897 | 1.004 | 1.591e-3 | 2 |
| grid 41x41 | 3:1:1:2 | best by cost model: strips by speed, across axis 0 | 1968 | 2.902 | 1.024 | 1.591e-3 | 2 |
| grid 41x41 | 3:1:1:2 | scattered | 26880 | 9.140 | 1.749 | 2.152e-2 | 2 |
| grid 161x161 | 2 equal | rectangles 1x2 | 2576 | 15.329 | 1.006 | 2.320e-3 | 1 |
| grid 161x161 | 2 equal | strips (weighted runs) | 2576 | 15.329 | 1.006 | 2.320e-3 | 1 |
| grid 161x161 | 2 equal | greedy | 2576 | 15.249 | 1.000 | 2.320e-3 | 1 |
| grid 161x161 | 2 equal | best by cost model: strips (rectangles 1x2) | 2576 | 15.329 | 1.006 | 2.320e-3 | 1 |
| grid 161x161 | 2 equal | scattered | 207368 | 117.648 | 1.000 | 1.662e-1 | 1 |
| grid 161x161 | 4 equal | rectangles 2x2 | 5152 | 9.857 | 1.012 | 4.381e-3 | 2 |
| grid 161x161 | 4 equal | strips (weighted runs) | 7728 | 11.016 | 1.019 | 6.442e-3 | 2 |
| grid 161x161 | 4 equal | greedy | 7728 | 11.057 | 1.000 | 6.442e-3 | 2 |
| grid 161x161 | 4 equal | best by cost model: rectangles 2x2 | 5152 | 9.857 | 1.012 | 4.381e-3 | 2 |
| grid 161x161 | 4 equal | scattered | 414720 | 112.161 | 1.000 | 3.320e-1 | 2 |
| grid 161x161 | 6 equal | rectangles 2x3 | 7728 | 9.102 | 1.012 | 6.442e-3 | 3 |
| grid 161x161 | 6 equal | strips (weighted runs) | 12880 | 8.923 | 1.006 | 1.056e-2 | 2 |
| grid 161x161 | 6 equal | greedy | 12880 | 8.897 | 1.000 | 1.056e-2 | 2 |
| grid 161x161 | 6 equal | best by cost model: strips (rectangles 1x6) | 12880 | 8.923 | 1.006 | 1.056e-2 | 2 |
| grid 161x161 | 6 equal | scattered | 414720 | 75.441 | 1.000 | 3.320e-1 | 2 |
| grid 161x161 | 9 equal | rectangles 3x3 | 10304 | 8.644 | 1.012 | 8.502e-3 | 4 |
| grid 161x161 | 9 equal | strips (weighted runs) | 20608 | 7.474 | 1.006 | 1.675e-2 | 2 |
| grid 161x161 | 9 equal | greedy | 20608 | 7.457 | 1.000 | 1.675e-2 | 2 |
| grid 161x161 | 9 equal | best by cost model: strips (rectangles 1x9) | 20608 | 7.474 | 1.006 | 1.675e-2 | 2 |
| grid 161x161 | 9 equal | scattered | 414720 | 50.961 | 1.000 | 3.320e-1 | 2 |
| grid 161x161 | 3:1:1:2 | strips (weighted runs) | 7728 | 8.279 | 1.000 | 6.442e-3 | 2 |
| grid 161x161 | 3:1:1:2 | greedy | 7728 | 8.279 | 1.000 | 6.442e-3 | 2 |
| grid 161x161 | 3:1:1:2 | best by cost model: strips by speed, across axis 0 | 7728 | 8.279 | 1.000 | 6.442e-3 | 2 |
| grid 161x161 | 3:1:1:2 | scattered | 414720 | 112.160 | 1.750 | 3.320e-1 | 2 |
| network 67-48-48-8 | 2 equal | rows (mlp_rows) | 1304 | 2.510 | 1.000 | 1.055e-3 | 1 |
| network 67-48-48-8 | 2 equal | greedy | 904 | 2.468 | 1.044 | 7.350e-4 | 1 |
| network 67-48-48-8 | 2 equal | scattered | 1304 | 2.246 | 1.000 | 1.055e-3 | 1 |
| network 67-48-48-8 | 3 equal | rows (mlp_rows) | 2608 | 3.445 | 1.008 | 2.098e-3 | 2 |
| network 67-48-48-8 | 3 equal | greedy | 2008 | 3.451 | 1.046 | 1.618e-3 | 2 |
| network 67-48-48-8 | 3 equal | scattered | 2608 | 3.269 | 1.008 | 2.098e-3 | 2 |
| network 67-48-48-8 | 4 equal | rows (mlp_rows) | 3912 | 4.407 | 1.000 | 3.141e-3 | 3 |
| network 67-48-48-8 | 4 equal | greedy | 2784 | 4.429 | 1.047 | 2.239e-3 | 3 |
| network 67-48-48-8 | 4 equal | scattered | 3912 | 4.279 | 1.000 | 3.141e-3 | 3 |

## What the table shows

1. **A partitioner that ignores locality is ruinous.**
   - On the grids, the scattered split sends 14 to 80 times the bytes of the best structured split, with 2 to 14
     times its step time.
   - With unequal devices it also loses the balance (load 1.75), because it ignores the speeds.
2. **Rectangles send the fewest bytes on grids, but not always the shortest step.**
   - With 4 or more equal devices, `best_rectangles` gives the least traffic: 41×41 on 9 devices, 2624 bytes
     against 5248 for strips or greedy.
   - Its blocks have more neighbours (up to 4 at 3×3). In this cost model every incoming link adds 1 ms of
     latency, which outweighs the bytes at these message sizes.
   - So strips are faster at 6 and 9 devices: on 41×41 with 9 devices, 2.86 ms against 4.64 ms. On 161×161, where
     messages are larger, rectangles win again at 4 devices (9.86 ms against 11.0 ms).
   - Which is better depends on how a real radio handles several neighbours: one after another, as modelled, or
     at the same time. **The model decides it, so the boards' measurement must settle it** (see the limits below).
3. **`greedy` finds strips, not rectangles, on grids.**
   - On every grid case it matches the strips' bytes exactly.
   - It balances better: load 1.000–1.004 against up to 1.098 for strips, because it moves single points rather
     than whole rows. That gives a slightly shorter step.
   - It never reaches the rectangles' lower byte count. Growing regions from a seed and moving single vertices
     does not discover the two-dimensional cut. That is the known weakness of greedy graph growing without a
     multilevel scheme (METIS uses coarsening for this).
   - With unequal speeds (3:1:1:2) greedy and weighted strips agree on bytes, and greedy is as fast or faster.
4. **On the network, the general partitioner beats the structure-aware split on bytes.**
   - `greedy` sends 23–31% fewer bytes than `mlp_rows`, and as much less energy: 2784 against 3912 bytes
     on 4 devices.
   - It does so by keeping the inputs and the rows that read them together, at a 4–5% imbalance.
   - The step time is about the same, because every device still needs most of the previous layer.
   - `mlp_rows` and the scattered split send the same bytes: when every row of a layer needs every input, any
     division of a layer's rows makes the whole previous layer travel to every device.
5. **Every split here keeps bit-exact results.** A partitioner only chooses where a vertex runs, not how it is
   computed (docs/2026-12-12-bit-exact-conditions.md). The choice is therefore free to optimise the costs above.

6. **Letting the cost model choose (issue #357) removes the guess between rectangles and strips.**
   - `best_grid_split` picks rectangles 2×2 at 4 devices and strips at 6 and 9 devices, on both grid sizes. With
     unequal devices it picks strips sized to the speeds.
   - Its step is never longer than either structured shape's.
   - Where strips are chosen, `greedy` is still up to 0.7% faster with the same bytes, because it balances single
     points.
     A last refinement step on the chosen shape could close that gap, at the price of irregular block borders.

## With measured instructions per point (added 2026-12-16, issue #395)

The table gives every grid point a placeholder of 10 operations per step. Issue #379 measured Dyne's own
solvers: about 53 instructions per point and step for heat and 82 for waves on large blocks
(`dyne_split::instructions`, WebAssembly instructions for one compiler). The same table with heat's 53.1 is
pinned as `crates/dyne-split/tests/compare-heat2d.md`
(`dyne-split-compare --ops-per-point heat2d`, checked in CI step 46). With it:

- every case's best shape by the cost model is the same as above;
- the order of the partitioners within each case is the same. The one exception is `greedy` on the 161×161 grid
  with speeds 3:1:1:2: it falls 0.05% behind the strips it tied with above;
- step times grow, by 1.3× on 41×41 with 9 devices and by 4.7× on 161×161 with 2 devices, because compute now
  weighs more against the link's latency.

So the conclusions above do not hinge on the placeholder for operations per point. Device speed and energy per
instruction are still placeholders; the board run of #340 measures them.

## Limits

- **Modelled, not measured.** The step time and energy come from the cost model with placeholder device and link
  figures. Real Wi-Fi between ESP32 boards has larger and more variable latency and shares one channel. Whether
  several neighbours are received one after another or overlap decides point 2. Issue #247 (energy of a radio
  transmission against a computation step) and the board run of #340 measure this; until then point 2 is a
  question, not a result.
- **No METIS.** The usual general partitioner is not linked (a separate decision). How much a multilevel scheme
  would close the gap of point 3 is not measured here.
- **Small sizes.** 41×41 and 161×161 grids, up to 9 devices, and one network. Larger grids make bytes matter more
  against latency and favour rectangles.
- **The firmware limit applies.** Splits with more than 4 neighbours on a device cannot run on `node-esp32` today.
  None of the structured splits here exceed it; the scattered split reaches it on the 41×41 grid with 9
  devices.

## What this suggests for the library

- **Grids on equal devices:**
  - keep `best_rectangles` when bytes or energy matter most;
  - choose strips (or greedy) when latency per neighbour dominates.
  - A cost-aware choice between the two from `evaluate` is a small next step.
- **Unequal devices on grids:** use greedy or weighted strips; plain rectangles are not built for them.
- **Networks:** greedy is the better default than plain row blocks on this example.
