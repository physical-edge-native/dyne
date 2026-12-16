# Conditions for bit-exact results in Dyne (issue #327)

*2026-12-12. Written by an AI assistant (Claude Code, the scheduled night run) for goal 4 of pena-meta
`decisions/2026-12-11-dyne-as-partitioning-library.md`. An internal reference in English; public wording drawn from it is
the maintainer's (level 2). Each condition names the test that backs it; "no test yet" is said where there is none.
Updated 2026-12-15 (#365): the library's conditions (A10–A15), the NaN rule (B4) and the f32 decision (B5); CI step 47
checks that every row names what backs it and that every CI step it cites exists. Updated 2026-12-16 (#403): the
library's entry point over a virtual network (A16), 3D grids and other graphs (A17), and models that break the
contract (B10).*

**Bit-exact** here means: the field computed by a split run (several devices, each with its block, exchanging border
values) has the same 64-bit pattern at every point as the field computed by one device on the whole domain, with the
same solver, the same inputs and the same number of steps.

## A. Where it holds, and why

| # | condition | why it gives the same bits | backed by |
|---|---|---|---|
| A1 | **Every point is updated by the same formula, with the same operands in the same order, whichever device holds it.** Border values come from the neighbour unchanged (the halo); the outer boundary is applied the same way. | the arithmetic of each point is identical, so IEEE 754 gives identical results | CI step 3 (`1d-16nodes`, `1d-steps0`); step 4 (`basic2x2`, `2d-steps0`, `3x2_uneven`); step 10 (native 2D, splits 1×1 to 8×8 and 3×5); step 11 (wider borders: k layers every k steps); step 12 (native 3D) |
| A2 | **Values that depend on position are computed from global grid indices, not from a device's local index or its own coordinate sum.** Initial conditions, source terms. | the same point gets the same inputs on every split | initial conditions: steps 3, 4, 10–12. Source terms: `source_heat_3x2`, `source_wave_2x2` (step 4, #320) |
| A3 | **A step waits until every border value of that step has arrived** (no step on stale or missing values). Lost messages are resent or waited for; late ones are matched by step number. | loss and delay change *when* a step happens, never *what* it computes | step 4: `loss10_lat`, `pause_part`; step 4b (a ring of waiting devices finishes under heavy loss); tutorial `tutorial-faults` (step 15) |
| A4 | **Pure, platform-independent arithmetic.** WebAssembly fixes IEEE 754 double behaviour. Elementary functions come from a pure-Rust `libm`, not the platform's C library. No fused multiply–add is introduced by the runtimes used. | the same operations give the same bits on every OS and CPU | CI on Linux, macOS and Windows against pinned CRCs: step 8 (12 scenarios against stored hashes), step 19 (pinned bits), step 21 (`bench-expected`). Ahead-of-time compilation on x86-64 kept the CRCs (#302, no CI) |
| A5 | **The same solver compiled differently gives the same bits:** WebAssembly against native, the device ("small") build against the full build, interpreter against ahead-of-time compilation. | the source fixes the arithmetic; builds only change speed and memory | native = WebAssembly: `crates/dyne-native/tests/wave2d_split.rs` (step 1) and step 10. Small = full: step 21 (`bench-expected`, committed and rebuilt); the learned solver's device build: step 43 (#288). Classic interpreter = fast interpreter = AOT: #300, #302 (PC, no CI) |
| A6 | **Nudging toward sensor readings applies the same readings at the same steps in the same order** on the device that owns each point and in the single-device run. | the assimilation is part of the same per-point arithmetic | step 19 (room tutorial: heat model nudged to 12 thermometer readings, `PASS (bit-exact)` with pinned CRC-32) |
| A7 | **A device that leaves and rejoins follows a schedule known to both runs.** The reference is the same blocks run in lockstep with the same leave and rejoin steps. | the computation is equal to a reference that has the same schedule; not to an uninterrupted run | step 4: `leave_2x2`, `leave_2x2_loss`, `leave_3x2_loss`, `leave_wave_2x2`, and the detection mode |
| A8 | **Mixed classical and learned devices** are compared with the split run of the same chain. A mixed chain has no single-device equivalent. | each device runs its own solver with A1–A4; the comparison is device for device | step 15: `field1d-mixed` (#290) |
| A9 | **Field output equals the computed field:** the files written are the values, byte for byte. | no conversion | step 13 (VTK, CRC read back); step 4: `field_every` (#323) |
| A10 | **Any split of the problem graph, not only rectangles,** runs every vertex with the same model update from its inputs' values at the start of the step (`dyne_split::exec::run`, a vertex-by-vertex executor) | the update of a vertex does not depend on which device holds it or how the vertices are grouped (A1 generalised to irregular, greedy and scattered splits) | step 1: `crates/dyne-split/tests/executor.rs` (heat and waves on rectangles, greedy regions and a scattered split; the wave equals dyne-native's own solver), `dyne_cases.rs` |
| A11 | **Real messages between threads** (`dyne_split::threads::run_threads`, one thread per device) give the same bits as the simulated executor, whatever the threads' timing | values are matched by step and vertex, not by arrival order | step 1: `crates/dyne-split/tests/executor.rs` (every split, run after run) |
| A12 | **A neural network's rows split across devices:** each row's weighted sum stays whole on one device, in the same order as on one device | the sum over a row is never divided between devices (B1 does not arise) | step 1: `crates/dyne-split/tests/mlp_split.rs`; step 44: `split-actor` mlp build on row and greedy splits of a 67-48-48-8 network equals `mlp-core`'s output bits; step 53: the library's `dyne_split::mlp_model::MlpVertices` through `split_and_run`, the best split and a three-device row split, both equal to `mlp-core`'s unsplit inference (#391) |
| A13 | **The devices' solver interface takes messages shuffled, stale and duplicated:** a message is matched to its link by id and to its step by number; stale ones are refused, duplicates are harmless | the values used are those of the right step, whatever the delivery | step 44: `split-actor` heat and waves on several simulated devices (#340, #354) against `exec::run` |
| A14 | **Blocks and runs of uneven size** (`dyne_split::partition::weighted_runs`), in the simulators as well as the executor | A1 holds for any block sizes; only the rule that chooses them changed | step 3: `1d-uneven` (with loss); step 4: `uneven-heat` (with loss), `uneven-wave` (#350) |
| A15 | **Exact configuration values on the boards:** floating-point settings are sent as the two 32-bit halves of their bits, not as decimals | no decimal parsing (`strtod`) is involved, which differed by one bit on 21 inputs (#346) | step 44: the boards' configurations written by `dyne-split-plan` drive the devices to the expected checksums |
| A16 | **The library's split runs over a virtual network** (`dyne_split::netrun`, `split_and_run` with `Options::network`): random loss with resending, delay with jitter so that messages arrive out of order, and partitions that heal, in deterministic virtual time | A3 for the library executor: a device computes a step only with every value of that step, matched by step and vertex; delivery changes when, not what | step 1: `crates/dyne-split/src/netrun.rs` (loss 0.3 with reordering, a healing partition, the same run for a seed) and the pipeline's own test; step 51: the heat example over loss 0.2 and up to 4 ms jitter (#397); step 56: the per-leg split over loss 0.1 (#401) |
| A17 | **Grids in 3D and graphs that are not grids** through the same executor and entry point: a 7-point 3D stencil split into slabs, columns and greedy regions, also cut along the third axis; a ring of oscillators with chords; a per-leg split by body structure | A10 does not depend on the shape of the graph or the dimension of the grid | step 54: `split_heat3d_on_pc` (#393); step 52: `split_ring_oscillators` (#383); step 56: `split_by_body` (#401) |

## B. Where it breaks, or is not claimed

| # | case | what happens | backed by |
|---|---|---|---|
| B1 | **A global reduction whose order depends on the split** (a sum, mean or norm over all devices computed per block and then combined, as a reduction tree does) | different splits give different last bits; floating-point addition is not associative. MPI implementations show the same behaviour when the process count changes (`docs/research/2026-12-12-splitting-survey-part1.md`) | `crates/dyne-native/tests/reduction_order.rs` (this issue): the block-wise sum differs for some splits; a sum over the values gathered by global index, in that fixed order, equals the single-device sum for every split. **Rule: Dyne's step has no global reduction; any future one must gather and sum in a fixed global order** |
| B2 | **Reordered border terms** (the same formula with its terms in another order at the borders) | the result changes in the last bits | step 15: `tutorial-broken` must fail (the tutorial's deliberately broken variant) |
| B3 | **One changed bit in a recorded field** is detected | (the comparison tools are exact, not approximate) | step 15: `field1d-compare` with one flipped value must fail; #290 the same for mixed chains |
| B4 | **NaN bit patterns** | IEEE 754 does not fix the payload of a NaN result, and runtimes differ. A NaN only appears in a run that has already diverged. The rule (#76, decided 2026-12-13): **the same bits for every result that is not a NaN**. A run with NaN or infinite values is reported as its own outcome, `DIVERGED`, not as a mismatch | step 45: a run forced past the stability limit prints `DIVERGED`, exits with 2, and no value differs where neither run has a NaN (`dyne-sim` 1D and `dyne-sim2d` 2D, #349). Research: `docs/research/2026-12-06-nan-bit-patterns.md` |
| B5 | **Single precision (f32) variants** | they give other results than the f64 solvers by design; f32 variants would be compared with each other, not with f64 | not planned: #71 decided to keep f64 on the devices for now |
| B6 | **A Python or C reference that uses the platform's C library** (`math.tanh`, `math.exp`, `math.expm1` in `scripts/onnx_check.py`) | the reference may differ in the last bits from the solver's pure-Rust `libm`; such checks use a stated tolerance instead of bit equality | step 21 (`onnx_check.py`: tanh, sigmoid and ELU models within 1e-14; the ReLU-only models, which need no elementary function, bit-exact with pinned CRC-32) |
| B7 | **Against the physical truth or an analytic solution** | not bit-exact by nature; compared with a stated tolerance and order of convergence | step 1 (`crates/dyne-native/tests/convergence.rs`) |
| B8 | **An uninterrupted run against a run where a device left** | different computations (A7 compares with a reference that has the same schedule) | not claimed |
| B9 | **Two different solvers on the same device** (a learned solver against the classical one) | different by design; their distance is bounded, not zero (`theory/guarantee/residual_bound.py`, #159/#197) | step 23 (the bound holds; it is not bit equality) |
| B10 | **A model whose update reads state shared between vertices** (a running sum over the vertices updated so far in a step, as a block reduction does): it breaks the contract of A10, that an update depends only on its arguments | the result depends on which vertices share a device and in what order they are visited. `split_and_run` reports "not bit-exact" and names the first step, vertex and device that differ, found by replaying both runs (#382) | step 1: `crates/dyne-split/src/pipeline.rs` (a deliberately order-dependent model: after step 4, vertex 10, device 1); step 52: the ring example's `--broken` mode must report a first difference |

## C. How to keep it when adding to Dyne

1. **Per-point arithmetic.** Write each point's update so that it uses only its own value, its neighbours' values
   (from the halo) and inputs computed from global indices and the global step (A1, A2).
2. **No layout-dependent reductions.** Do not add a reduction across devices whose order depends on the layout. If a
   global value is needed, gather it by global index and reduce in that order (B1).
3. **Pure functions only.** Use `libm` (pure Rust), not the platform's math library, in anything that runs on the
   devices or in the reference (A4).
4. **A test with each new solver or option.** Add a split-against-single check to `scripts/ci-check.sh` (step 4 for
   `dyne-sim2d`, step 10–12 for `dyne-native`), with loss and delay. Add a pinned CRC where the result should not
   change across operating systems (A3, A4).
5. **New splits go through `dyne-split`.** A split described as a `dyne_split::Split` keeps A10–A14. Choosing it by
   cost (`best_grid_split`, `greedy`) changes where vertices run, never how they are computed.
6. **Check a new model with `split_and_run`.** It runs the split against the single-device run bit for bit, over a
   lossy, reordering network with `Options::network` (A16), and names the first difference if the model breaks the
   contract (B10). Keep the example's output pinned in `scripts/ci-check.sh`.
