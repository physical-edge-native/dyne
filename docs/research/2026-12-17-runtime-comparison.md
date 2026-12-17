# One board's heat plan under three runtimes on one PC

Issue #459. Written by an AI assistant (Claude Code), 2026-12-17.

## What was run

The 41×41 heat plan of the hardware day (#340), all on one board, for 200 steps. It was run three ways on the same
PC:

- **native Rust:** `dyne_split::exec::run`, dyne-split's reference executor, with the model `HeatGrid`;
- **wasmi:** the boards' solver `split-actor.wasm`, configured as a board is (`dyne_cfg` pairs, then `dyne_init2d`),
  under wasmi 0.47.2, an interpreter. This is the runtime of dyne's simulated boards;
- **wasmtime:** the same `.wasm` and configuration under wasmtime 51.0.0, a compiling runtime, through its Python
  package (`scripts/runtime_compare_wasmtime.py`).

Commands: `cargo run --release -p dyne-split --example runtime_compare -- CFG.json`, then
`python scripts/runtime_compare_wasmtime.py CFG.json crates/split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm`.

## Result

**All three give the plan's expected CRC-32, `0x0626d0eb`.** CI step 57 checks this on Linux, macOS and Windows.

Times on the machine of this session: a cloud container with 4 vCPUs reported as "Intel(R) Xeon(R) Processor",
rustc 1.97.0, release build. Three runs each:

| Runtime | µs per step (3 runs) |
|---|---|
| native Rust (`exec::run`) | 341, 340, 338 |
| `split-actor.wasm` under wasmi | 315, 323, 310 |
| `split-actor.wasm` under wasmtime | 34, 35, 33 |

## What this says, and what it does not

- **The bits do not depend on the runtime.** That is the point of running the boards' own `.wasm` on the PC.
- **The native row is not a fast native solver.** `exec::run` is dyne-split's general executor: every vertex
  reads its inputs through a closure over the split, for any problem graph. It exists to be the bit-exact reference,
  not to be fast, so it is slower here than the interpreted solver, which was written for one grid. A hand-written
  native heat solver would be much faster than both.
- **wasmi and wasmtime run the same instructions.** Here wasmtime's compiled code is about 9× faster than wasmi's
  interpreter. The simulated boards use wasmi because it counts instructions (fuel) deterministically on every OS
  (#375, #419), not for speed.
- **Nothing here is about the boards.** The ESP32 boards run WAMR, in interpreter or ahead-of-time mode (bench-c5).
  Their time per step is measured on the hardware day (#340). The 100 ns per instruction of `predict_board_steps`
  remains a placeholder.
- **No general claim** is made about which runtime is better. The times are for one plan on one machine, with each
  runtime's defaults.

## Sources

- `crates/dyne-split/examples/runtime_compare.rs`, `scripts/runtime_compare_wasmtime.py`, CI step 57.
- `crates/dyne-split/src/boards_sim.rs` (`make_board`: how a board is configured).
