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
- **General:**
  - `greedy`, which grows one region per device from a seed and then moves border vertices while that lowers the
    cut, without exceeding a 5% imbalance;
  - `multilevel` (added 2026-12-17, issue #443), the scheme of the usual general graph partitioners (METIS, KaHIP,
    Scotch), written inside dyne-split with no outside dependency: the graph is coarsened by heavy-edge matching,
    the coarsest graph is split by region growing, and the split is projected back with boundary refinement at
    every level;
  - `multilevel` with at most 4 neighbours per device (added 2026-12-17, issue #445), `node-esp32`'s limit: the
    coarsest graph is split into consecutive runs of a breadth-first order, and refinement never raises the
    devices' neighbours over the limit;
  - `greedy` with at most 4 neighbours (added 2026-12-17, issue #449): regions grown along a breadth-first order,
    one consecutive run per device, then refined vertex by vertex under the same rule.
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
- **max neighbours:** the most devices one device exchanges with. `node-esp32` allows at most 4;
- **bit-exact** (added with issue #443): every split is run, and compared bit for bit with one device. On the grids
  this is split-actor's heat model (`HeatGrid`) for 10 steps; on the network it is the 67-48-48-8 model of
  split-actor's network build, one inference.

**The device and link figures are placeholders, the same for every row:**
- devices: 10^7 operations per second and 10^-9 J per operation;
- links: 10^6 bytes per second, 1 ms latency, no loss and 10^-7 J per bit.

They are not measurements of the ESP32 boards; issue #247 measures the energy. So compare rows within one case, not
the absolute numbers. A grid point costs 10 operations, keeps 16 bytes and sends 8. Heat and waves share this
graph, the 5-point stencil, and differ only in operations per point.

## Table

| case | devices | partitioner | bytes/step | step (ms) | max load / ideal | J/step | max neighbours | bit-exact |
|---|---|---|---:|---:|---:|---:|---:|---|
| grid 41x41 | 2 equal | rectangles 1x2 | 656 | 2.189 | 1.024 | 5.416e-4 | 1 | yes |
| grid 41x41 | 2 equal | strips (weighted runs) | 656 | 2.189 | 1.024 | 5.416e-4 | 1 | yes |
| grid 41x41 | 2 equal | greedy | 656 | 2.169 | 1.001 | 5.416e-4 | 1 | yes |
| grid 41x41 | 2 equal | greedy, at most 4 neighbours | 656 | 2.169 | 1.001 | 5.416e-4 | 1 | yes |
| grid 41x41 | 2 equal | multilevel | 848 | 2.303 | 1.046 | 6.952e-4 | 1 | yes |
| grid 41x41 | 2 equal | multilevel, at most 4 neighbours | 832 | 2.298 | 1.049 | 6.824e-4 | 1 | yes |
| grid 41x41 | 2 equal | best by cost model: strips (rectangles 1x2) | 656 | 2.189 | 1.024 | 5.416e-4 | 1 | yes |
| grid 41x41 | 2 equal | scattered | 13448 | 8.568 | 1.001 | 1.078e-2 | 1 | yes |
| grid 41x41 | 4 equal | rectangles 2x2 | 1312 | 2.777 | 1.049 | 1.066e-3 | 2 | yes |
| grid 41x41 | 4 equal | strips (weighted runs) | 1968 | 3.066 | 1.073 | 1.591e-3 | 2 | yes |
| grid 41x41 | 4 equal | greedy | 1968 | 3.077 | 1.002 | 1.591e-3 | 2 | yes |
| grid 41x41 | 4 equal | greedy, at most 4 neighbours | 1600 | 2.982 | 1.004 | 1.297e-3 | 2 | yes |
| grid 41x41 | 4 equal | multilevel | 1616 | 3.984 | 1.028 | 1.310e-3 | 3 | yes |
| grid 41x41 | 4 equal | multilevel, at most 4 neighbours | 2336 | 3.208 | 1.028 | 1.886e-3 | 2 | yes |
| grid 41x41 | 4 equal | best by cost model: rectangles 2x2 | 1312 | 2.777 | 1.049 | 1.066e-3 | 2 | yes |
| grid 41x41 | 4 equal | scattered | 26880 | 9.141 | 1.002 | 2.152e-2 | 2 | yes |
| grid 41x41 | 6 equal | rectangles 2x3 | 1968 | 3.742 | 1.049 | 1.591e-3 | 3 | yes |
| grid 41x41 | 6 equal | strips (weighted runs) | 3280 | 2.943 | 1.024 | 2.641e-3 | 2 | yes |
| grid 41x41 | 6 equal | greedy | 3280 | 2.937 | 1.003 | 2.641e-3 | 2 | yes |
| grid 41x41 | 6 equal | greedy, at most 4 neighbours | 2512 | 2.874 | 1.007 | 2.026e-3 | 2 | yes |
| grid 41x41 | 6 equal | multilevel | 2736 | 4.928 | 1.035 | 2.206e-3 | 4 | yes |
| grid 41x41 | 6 equal | multilevel, at most 4 neighbours | 3368 | 5.058 | 1.049 | 2.711e-3 | 4 | yes |
| grid 41x41 | 6 equal | best by cost model: strips (rectangles 1x6) | 3280 | 2.943 | 1.024 | 2.641e-3 | 2 | yes |
| grid 41x41 | 6 equal | scattered | 26880 | 6.761 | 1.003 | 2.152e-2 | 2 | yes |
| grid 41x41 | 9 equal | rectangles 3x3 | 2624 | 4.644 | 1.049 | 2.116e-3 | 4 | yes |
| grid 41x41 | 9 equal | strips (weighted runs) | 5248 | 2.861 | 1.098 | 4.215e-3 | 2 | yes |
| grid 41x41 | 9 equal | greedy | 5248 | 2.843 | 1.001 | 4.215e-3 | 2 | yes |
| grid 41x41 | 9 equal | greedy, at most 4 neighbours | 3840 | 2.815 | 1.023 | 3.089e-3 | 2 | yes |
| grid 41x41 | 9 equal | multilevel | 4080 | 6.610 | 1.049 | 3.281e-3 | 6 | yes |
| grid 41x41 | 9 equal | multilevel, at most 4 neighbours | 4944 | 4.880 | 1.028 | 3.972e-3 | 4 | yes |
| grid 41x41 | 9 equal | best by cost model: strips (rectangles 1x9) | 5248 | 2.861 | 1.098 | 4.215e-3 | 2 | yes |
| grid 41x41 | 9 equal | scattered | 52480 | 10.027 | 1.001 | 4.200e-2 | 4 | yes |
| grid 41x41 | 3:1:1:2 | strips (weighted runs) | 1968 | 2.902 | 1.024 | 1.591e-3 | 2 | yes |
| grid 41x41 | 3:1:1:2 | greedy | 1968 | 2.897 | 1.004 | 1.591e-3 | 2 | yes |
| grid 41x41 | 3:1:1:2 | greedy, at most 4 neighbours | 1736 | 2.852 | 1.016 | 1.406e-3 | 2 | yes |
| grid 41x41 | 3:1:1:2 | multilevel | 1776 | 3.888 | 1.033 | 1.438e-3 | 3 | yes |
| grid 41x41 | 3:1:1:2 | multilevel, at most 4 neighbours | 2296 | 4.024 | 1.041 | 1.854e-3 | 3 | yes |
| grid 41x41 | 3:1:1:2 | best by cost model: strips by speed, across axis 0 | 1968 | 2.902 | 1.024 | 1.591e-3 | 2 | yes |
| grid 41x41 | 3:1:1:2 | scattered | 26880 | 9.140 | 1.749 | 2.152e-2 | 2 | yes |
| grid 161x161 | 2 equal | rectangles 1x2 | 2576 | 15.329 | 1.006 | 2.320e-3 | 1 | yes |
| grid 161x161 | 2 equal | strips (weighted runs) | 2576 | 15.329 | 1.006 | 2.320e-3 | 1 | yes |
| grid 161x161 | 2 equal | greedy | 2576 | 15.249 | 1.000 | 2.320e-3 | 1 | yes |
| grid 161x161 | 2 equal | greedy, at most 4 neighbours | 2576 | 15.249 | 1.000 | 2.320e-3 | 1 | yes |
| grid 161x161 | 2 equal | multilevel | 3328 | 16.038 | 1.032 | 2.922e-3 | 1 | yes |
| grid 161x161 | 2 equal | multilevel, at most 4 neighbours | 3824 | 15.967 | 1.007 | 3.318e-3 | 1 | yes |
| grid 161x161 | 2 equal | best by cost model: strips (rectangles 1x2) | 2576 | 15.329 | 1.006 | 2.320e-3 | 1 | yes |
| grid 161x161 | 2 equal | scattered | 207368 | 117.648 | 1.000 | 1.662e-1 | 1 | yes |
| grid 161x161 | 4 equal | rectangles 2x2 | 5152 | 9.857 | 1.012 | 4.381e-3 | 2 | yes |
| grid 161x161 | 4 equal | strips (weighted runs) | 7728 | 11.016 | 1.019 | 6.442e-3 | 2 | yes |
| grid 161x161 | 4 equal | greedy | 7728 | 11.057 | 1.000 | 6.442e-3 | 2 | yes |
| grid 161x161 | 4 equal | greedy, at most 4 neighbours | 6240 | 10.682 | 1.000 | 5.251e-3 | 2 | yes |
| grid 161x161 | 4 equal | multilevel | 6672 | 11.952 | 1.047 | 5.597e-3 | 3 | yes |
| grid 161x161 | 4 equal | multilevel, at most 4 neighbours | 10040 | 12.032 | 1.037 | 8.291e-3 | 2 | yes |
| grid 161x161 | 4 equal | best by cost model: rectangles 2x2 | 5152 | 9.857 | 1.012 | 4.381e-3 | 2 | yes |
| grid 161x161 | 4 equal | scattered | 414720 | 112.161 | 1.000 | 3.320e-1 | 2 | yes |
| grid 161x161 | 6 equal | rectangles 2x3 | 7728 | 9.102 | 1.012 | 6.442e-3 | 3 | yes |
| grid 161x161 | 6 equal | strips (weighted runs) | 12880 | 8.923 | 1.006 | 1.056e-2 | 2 | yes |
| grid 161x161 | 6 equal | greedy | 12880 | 8.897 | 1.000 | 1.056e-2 | 2 | yes |
| grid 161x161 | 6 equal | greedy, at most 4 neighbours | 9776 | 8.658 | 1.000 | 8.080e-3 | 2 | yes |
| grid 161x161 | 6 equal | multilevel | 11808 | 12.320 | 1.050 | 9.706e-3 | 5 | yes |
| grid 161x161 | 6 equal | multilevel, at most 4 neighbours | 16128 | 12.201 | 1.156 | 1.316e-2 | 4 | yes |
| grid 161x161 | 6 equal | best by cost model: strips (rectangles 1x6) | 12880 | 8.923 | 1.006 | 1.056e-2 | 2 | yes |
| grid 161x161 | 6 equal | scattered | 414720 | 75.441 | 1.000 | 3.320e-1 | 2 | yes |
| grid 161x161 | 9 equal | rectangles 3x3 | 10304 | 8.644 | 1.012 | 8.502e-3 | 4 | yes |
| grid 161x161 | 9 equal | strips (weighted runs) | 20608 | 7.474 | 1.006 | 1.675e-2 | 2 | yes |
| grid 161x161 | 9 equal | greedy | 20608 | 7.457 | 1.000 | 1.675e-2 | 2 | yes |
| grid 161x161 | 9 equal | greedy, at most 4 neighbours | 14976 | 7.316 | 1.001 | 1.224e-2 | 2 | yes |
| grid 161x161 | 9 equal | multilevel | 19640 | 11.522 | 1.081 | 1.597e-2 | 7 | yes |
| grid 161x161 | 9 equal | multilevel, at most 4 neighbours | 21880 | 10.296 | 1.050 | 1.776e-2 | 4 | yes |
| grid 161x161 | 9 equal | best by cost model: strips (rectangles 1x9) | 20608 | 7.474 | 1.006 | 1.675e-2 | 2 | yes |
| grid 161x161 | 9 equal | scattered | 414720 | 50.961 | 1.000 | 3.320e-1 | 2 | yes |
| grid 161x161 | 3:1:1:2 | strips (weighted runs) | 7728 | 8.279 | 1.000 | 6.442e-3 | 2 | yes |
| grid 161x161 | 3:1:1:2 | greedy | 7728 | 8.279 | 1.000 | 6.442e-3 | 2 | yes |
| grid 161x161 | 3:1:1:2 | greedy, at most 4 neighbours | 6744 | 8.091 | 1.001 | 5.654e-3 | 2 | yes |
| grid 161x161 | 3:1:1:2 | multilevel | 7064 | 8.995 | 1.049 | 5.910e-3 | 3 | yes |
| grid 161x161 | 3:1:1:2 | multilevel, at most 4 neighbours | 8840 | 9.827 | 1.043 | 7.331e-3 | 3 | yes |
| grid 161x161 | 3:1:1:2 | best by cost model: strips by speed, across axis 0 | 7728 | 8.279 | 1.000 | 6.442e-3 | 2 | yes |
| grid 161x161 | 3:1:1:2 | scattered | 414720 | 112.160 | 1.750 | 3.320e-1 | 2 | yes |
| grid 24x20x16 | 2 equal | blocks 2x1x1 | 5120 | 7.400 | 1.000 | 4.173e-3 | 1 | yes |
| grid 24x20x16 | 2 equal | slabs (weighted runs) | 7680 | 8.680 | 1.000 | 6.221e-3 | 1 | yes |
| grid 24x20x16 | 2 equal | greedy | 7680 | 8.680 | 1.000 | 6.221e-3 | 1 | yes |
| grid 24x20x16 | 2 equal | greedy, at most 4 neighbours | 4640 | 7.160 | 1.000 | 3.789e-3 | 1 | yes |
| grid 24x20x16 | 2 equal | multilevel | 7272 | 8.656 | 1.050 | 5.894e-3 | 1 | yes |
| grid 24x20x16 | 2 equal | multilevel, at most 4 neighbours | 9640 | 9.704 | 1.000 | 7.789e-3 | 1 | yes |
| grid 24x20x16 | 2 equal | best by cost model: blocks 2x1x1 | 5120 | 7.400 | 1.000 | 4.173e-3 | 1 | yes |
| grid 24x20x16 | 2 equal | scattered | 61440 | 35.560 | 1.000 | 4.923e-2 | 1 | yes |
| grid 24x20x16 | 4 equal | blocks 2x2x1 | 11264 | 6.736 | 1.000 | 9.088e-3 | 2 | yes |
| grid 24x20x16 | 4 equal | slabs (weighted runs) | 23040 | 11.600 | 1.000 | 1.851e-2 | 2 | yes |
| grid 24x20x16 | 4 equal | greedy | 23040 | 11.600 | 1.000 | 1.851e-2 | 2 | yes |
| grid 24x20x16 | 4 equal | greedy, at most 4 neighbours | 12320 | 8.144 | 1.021 | 9.933e-3 | 2 | yes |
| grid 24x20x16 | 4 equal | multilevel | 15360 | 10.040 | 1.000 | 1.236e-2 | 3 | yes |
| grid 24x20x16 | 4 equal | multilevel, at most 4 neighbours | 17304 | 9.768 | 1.033 | 1.392e-2 | 3 | yes |
| grid 24x20x16 | 4 equal | best by cost model: blocks 2x2x1 | 11264 | 6.736 | 1.000 | 9.088e-3 | 2 | yes |
| grid 24x20x16 | 4 equal | scattered | 117760 | 34.640 | 1.000 | 9.428e-2 | 2 | yes |
| grid 24x20x16 | 6 equal | blocks 3x2x1 | 16384 | 7.864 | 1.000 | 1.318e-2 | 3 | yes |
| grid 24x20x16 | 6 equal | slabs (weighted runs) | 38400 | 11.120 | 1.125 | 3.080e-2 | 2 | yes |
| grid 24x20x16 | 6 equal | greedy | 38400 | 10.960 | 1.000 | 3.080e-2 | 2 | yes |
| grid 24x20x16 | 6 equal | greedy, at most 4 neighbours | 19712 | 7.813 | 1.023 | 1.585e-2 | 2 | yes |
| grid 24x20x16 | 6 equal | multilevel | 17920 | 8.120 | 1.000 | 1.441e-2 | 3 | yes |
| grid 24x20x16 | 6 equal | multilevel, at most 4 neighbours | 29704 | 12.936 | 1.050 | 2.384e-2 | 4 | yes |
| grid 24x20x16 | 6 equal | best by cost model: blocks 3x2x1 | 16384 | 7.864 | 1.000 | 1.318e-2 | 3 | yes |
| grid 24x20x16 | 6 equal | scattered | 117760 | 23.760 | 1.000 | 9.428e-2 | 2 | yes |
| grid 24x20x16 | 9 equal | blocks 3x3x1 | 22528 | 8.736 | 1.050 | 1.810e-2 | 4 | yes |
| grid 24x20x16 | 9 equal | slabs (weighted runs) | 61440 | 10.640 | 1.125 | 4.923e-2 | 2 | yes |
| grid 24x20x16 | 9 equal | greedy | 60992 | 11.534 | 1.003 | 4.887e-2 | 3 | yes |
| grid 24x20x16 | 9 equal | greedy, at most 4 neighbours | 30480 | 7.614 | 1.024 | 2.446e-2 | 2 | yes |
| grid 24x20x16 | 9 equal | multilevel | 29584 | 10.800 | 1.050 | 2.374e-2 | 6 | yes |
| grid 24x20x16 | 9 equal | multilevel, at most 4 neighbours | 43104 | 11.712 | 1.050 | 3.456e-2 | 4 | yes |
| grid 24x20x16 | 9 equal | best by cost model: blocks 3x3x1 | 22528 | 8.736 | 1.050 | 1.810e-2 | 4 | yes |
| grid 24x20x16 | 9 equal | scattered | 240256 | 32.134 | 1.001 | 1.923e-1 | 4 | yes |
| grid 24x20x16 | 3:1:1:2 | slabs (weighted runs) | 23040 | 10.640 | 1.094 | 1.851e-2 | 2 | yes |
| grid 24x20x16 | 3:1:1:2 | greedy | 23040 | 10.778 | 1.001 | 1.851e-2 | 2 | yes |
| grid 24x20x16 | 3:1:1:2 | greedy, at most 4 neighbours | 13264 | 7.710 | 1.019 | 1.069e-2 | 2 | yes |
| grid 24x20x16 | 3:1:1:2 | multilevel | 14288 | 8.384 | 1.050 | 1.151e-2 | 3 | yes |
| grid 24x20x16 | 3:1:1:2 | multilevel, at most 4 neighbours | 19288 | 9.312 | 1.050 | 1.551e-2 | 3 | yes |
| grid 24x20x16 | 3:1:1:2 | best by cost model: slabs by speed, across axis 0 | 15360 | 8.400 | 1.167 | 1.236e-2 | 2 | yes |
| grid 24x20x16 | 3:1:1:2 | scattered | 117760 | 34.640 | 1.750 | 9.428e-2 | 2 | yes |
| network 67-48-48-8 | 2 equal | rows (mlp_rows) | 1304 | 2.510 | 1.000 | 1.055e-3 | 1 | yes |
| network 67-48-48-8 | 2 equal | greedy | 904 | 2.468 | 1.044 | 7.350e-4 | 1 | yes |
| network 67-48-48-8 | 2 equal | greedy, at most 4 neighbours | 904 | 2.468 | 1.044 | 7.350e-4 | 1 | yes |
| network 67-48-48-8 | 2 equal | multilevel | 944 | 2.474 | 1.047 | 7.670e-4 | 1 | yes |
| network 67-48-48-8 | 2 equal | multilevel, at most 4 neighbours | 944 | 2.474 | 1.047 | 7.670e-4 | 1 | yes |
| network 67-48-48-8 | 2 equal | scattered | 1304 | 2.246 | 1.000 | 1.055e-3 | 1 | yes |
| network 67-48-48-8 | 3 equal | rows (mlp_rows) | 2608 | 3.445 | 1.008 | 2.098e-3 | 2 | yes |
| network 67-48-48-8 | 3 equal | greedy | 2008 | 3.451 | 1.046 | 1.618e-3 | 2 | yes |
| network 67-48-48-8 | 3 equal | greedy, at most 4 neighbours | 2024 | 3.459 | 1.046 | 1.631e-3 | 2 | yes |
| network 67-48-48-8 | 3 equal | multilevel | 2040 | 3.461 | 1.028 | 1.644e-3 | 2 | yes |
| network 67-48-48-8 | 3 equal | multilevel, at most 4 neighbours | 2040 | 3.461 | 1.028 | 1.644e-3 | 2 | yes |
| network 67-48-48-8 | 3 equal | scattered | 2608 | 3.269 | 1.008 | 2.098e-3 | 2 | yes |
| network 67-48-48-8 | 4 equal | rows (mlp_rows) | 3912 | 4.407 | 1.000 | 3.141e-3 | 3 | yes |
| network 67-48-48-8 | 4 equal | greedy | 2784 | 4.429 | 1.047 | 2.239e-3 | 3 | yes |
| network 67-48-48-8 | 4 equal | greedy, at most 4 neighbours | 2784 | 4.429 | 1.047 | 2.239e-3 | 3 | yes |
| network 67-48-48-8 | 4 equal | multilevel | 2984 | 4.429 | 1.047 | 2.399e-3 | 3 | yes |
| network 67-48-48-8 | 4 equal | multilevel, at most 4 neighbours | 2984 | 4.429 | 1.047 | 2.399e-3 | 3 | yes |
| network 67-48-48-8 | 4 equal | scattered | 3912 | 4.279 | 1.000 | 3.141e-3 | 3 | yes |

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

## The multilevel partitioner (added 2026-12-17, issue #443)

- **All 70 rows (then) are bit-exact**, `multilevel` included, as point 5 says they must be.
- **On grids with 4 or more devices, `multilevel` sends fewer bytes than `greedy` and the strips, but more than the
  rectangles.** For example 1616 bytes against 1968 and 1312 on 41×41 with 4 devices, and 6672 against 7728 and 5152
  on 161×161 with 4. Coarsening lets it find a two-dimensional cut, the weakness of greedy noted in point 3, but its
  regions are irregular.
- **Irregular regions have more neighbours, so its step is the longest in this cost model.** It reaches 6 and 7
  neighbours with 9 devices, over `node-esp32`'s limit of 4, and its step is up to 2.3× the fastest shape's
  (41×41 on 9 devices: 6.61 ms against 2.84 ms). Every neighbour adds a link latency in this model (point 2).
- **With 2 devices it is worse than a straight cut** (848 against 656 bytes on 41×41). This implementation's
  refinement is one simple boundary pass per level, not the Fiduccia–Mattheyses refinement of METIS, and it does
  not straighten the border.
- **On the network it lands between `greedy` and `mlp_rows`**, for example 2984 bytes on 4 devices against 2784 and
  3912, within the same balance.
- **What this says for Dyne's own problems:** on grids, the structure-aware shapes, chosen by the cost model, are
  better than a general multilevel partitioner on every measure here except bytes against strips. On graphs without
  that structure (the network), the general partitioners are the ones to use. `greedy` is still the better of the
  two here. A full multilevel partitioner (METIS itself) would do better on bytes than this small one. It would not
  remove the extra neighbours, which the boards' measurement (#340) prices.

### With the boards' neighbour limit (added 2026-12-17, issue #445)

- **Every row with the limit has at most 4 neighbours, and all 83 rows are bit-exact.**
- **The limit costs bytes.** The breadth-first runs are diagonal strips, so they cut more than free `multilevel`
  and more than straight strips. For example 2336 bytes on 41×41 with 4 devices, against 1616 without the limit and
  1968 for strips; and 21880 on 161×161 with 9, against 19640 and 20608.
- **Its step is shorter than free `multilevel` with many devices**, because the neighbours, not the bytes,
  dominate this cost model at these sizes: 4.88 ms against 6.61 ms on 41×41 with 9. It is still behind the strips
  (2.84 ms).
- **One case loses the balance:** 161×161 with 6 devices reaches a load of 1.156. Refinement cannot move enough
  vertices without breaking the limit.
- **On the network nothing changes:** free `multilevel` already stays within 3 neighbours there.
- **Where the limit cannot be met**, `board::board_configs` refuses the plan with a readable reason, for example
  "board 3 would exchange with 6 boards; node-esp32 allows at most 4".

## A 3D grid (added 2026-12-17, issue #447)

The project rule is to choose no design that cannot extend to 3D. The 24×20×16 grid (7-point stencil, the same
placeholder of 10 operations per point) runs every partitioner. The bit check runs a 3D heat model.

- **All 34 rows are bit-exact.** The same code splits 2D and 3D: `rectangles`, `best_rectangles` and
  `best_grid_split` take the dimension as a parameter, and `greedy` and `multilevel` work on any graph.
- **The cost model chooses blocks on equal devices** (2×1×1 up to 3×3×1). For example 11264 bytes and 6.74 ms on
  4 devices, against 23040 bytes and 11.60 ms for slabs and `greedy`.
- **Multilevel does much better in 3D than in 2D.** It roughly halves the bytes of slabs and `greedy` (15360
  against 23040 on 4 devices), and on 6 devices comes within 9 % of the blocks (17920 against 16384 bytes, 8.12
  against 7.86 ms).
- **With unequal speeds (3:1:1:2), multilevel is the best row:** 14288 bytes and 8.38 ms, against 15360 bytes and
  8.40 ms for the cost model's slabs. Plain blocks are not built for unequal devices.
- **`greedy` stays at slabs**, as on 2D grids: growing one region from a seed does not find a cut across two axes.
- **The neighbour limit costs more bytes in 3D** (17304 against 15360 on 4 devices, 43104 against 29584 on 9),
  as the breadth-first runs are thin slanted slabs.

## Greedy with the neighbour limit (added 2026-12-17, issue #449)

- **All 135 rows are bit-exact**, and every grid row of `greedy, at most 4 neighbours` has at most 2 neighbours.
- **On the grids it is the fastest row in 10 of the 15 cases**, and it sends fewer bytes than plain `greedy` and
  the strips in every case with 4 or more devices. For example, 161×161 on 9 devices takes 7.32 ms with 14976
  bytes, against 7.46 ms with 20608 for `greedy`. On the 3D grid with 2 devices it takes 7.16 ms with 4640 bytes,
  against 7.40 ms with 5120 for the 2×1×1 blocks.
  - **Why:** the breadth-first runs start from a corner, so the cuts run diagonally across the grid. They are
    shorter than straight strips for thin regions, and each region still borders only the one before and the one
    after it. Refinement then moves single vertices, as `greedy` does.
  - **Where it loses:** with 4 equal devices the cost model's 2×2 rectangles (2D) or 2×2×1 blocks (3D) are faster.
- **On the network nothing changes** at 2 to 4 devices. On dense networks with 6 or more devices the limit may be
  out of reach: every device holding rows of a layer needs the whole layer before it. The 67-48-48-8 network keeps
  5 neighbours on 6 devices with or without the limit; there `board_configs` refuses the plan with a readable
  reason (issue #445).
- **What this suggests:** breadth-first runs are a strong default for grids under the boards' limit. Whether the
  diagonal cuts keep their lead on the boards is for the hardware day (#340): the cost model counts bytes and
  neighbours, not the shape of a cut.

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
- **No METIS.** The usual general partitioner is not linked (a separate decision). The small multilevel partitioner
  of issue #443 shows the direction (fewer bytes than greedy on grids, more neighbours). METIS's own refinement
  would do better than it on bytes.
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
