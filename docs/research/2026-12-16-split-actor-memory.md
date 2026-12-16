# Where split-actor's linear memory goes, and how to shrink the network build

Issue #427. Written by an AI assistant (Claude Code), 2026-12-16. No code is changed by this note.

## Why

`split-actor` is the WebAssembly solver the ESP32 boards run for dyne-split plans (#340). All its state is in
fixed-size static arrays, so its linear memory does not depend on the plan. #424 put the device builds' sizes into
dyne-split's memory check:

- heat and waves: 2 pages of 64 KiB (128 KiB);
- with the network (`--features mlp`, the 67-48-48-8 test model built in): 4 pages (256 KiB).

The WebAssembly runtime on the board needs memory on top of that. The examples assume 130 KiB free for the solver,
a placeholder (`split_on_small_ram`: 25 % of the ESP32's 520 KiB of on-chip SRAM, from the datasheet). Against that
placeholder, the network build does not fit. This note lists what fills each build and what could shrink it.

## What fills the linear memory

Sizes for wasm32 (`usize` is 4 bytes), from the constants in `crates/split-actor/src/lib.rs` and
`crates/mlp-core/src/lib.rs`. The data-segment sizes were read from the two device builds (8 KiB stack,
`RUSTFLAGS="-C link-arg=-zstack-size=8192"`) at main a2b36a1.

| Part | Formula | Heat/waves | Network build |
|---|---|---:|---:|
| Stack | linker setting | 8.0 KiB | 8.0 KiB |
| Data segments | read from the .wasm | 1.7 KiB | 49.1 KiB (the built-in `.dynm` is 47.0 KiB) |
| Own values `u`, `next`, `prev` | 3 × `OWN_MAX` (2048) × 8 B | 48.0 KiB | 48.0 KiB |
| Own vertex list | `OWN_MAX` × 4 B | 8.0 KiB | 8.0 KiB |
| Send and receive lists | 2 × 4 links × `LINK_MAX` (512) × 4 B | 16.0 KiB | 16.0 KiB |
| Received values | 4 × `LINK_MAX` × 8 B | 16.0 KiB | 16.0 KiB |
| Message work area | 4 × (36 + 8 × `LINK_MAX`) + 4 B | 16.1 KiB | 16.1 KiB |
| Table from vertex to slot (#421) | `SLOT_MAX` × 2 B | 8.0 KiB | 4.0 KiB |
| Model inputs | `INPUT_MAX` (256) × 8 B | 2.0 KiB | 2.0 KiB |
| mlp-core load buffer | 24 + 16 × 16 + 16 + 8 × `PARAM_MAX` (8192) B | — | 64.3 KiB |
| mlp-core input and output | 2 × `IO_CAP` (1024) × 8 B | — | 16.0 KiB |
| mlp-core activations and layers | 2 × 256 × 8 B + 16 × 16 B | — | 4.3 KiB |
| **Total (estimate)** | | **about 124.6 KiB → 2 pages** | **about 254 KiB → 4 pages** |

The estimates leave out a few small fields and alignment padding. Both totals sit just under their page boundary
(about 3 KiB and 2 KiB spare). That is consistent with #421: a 32 KiB table took the heat build to 3 pages, and the
8 KiB table did not.

Two things stand out in the network build:

1. **The model is held twice.** It sits once in the data segment (`include_bytes!`), and `mlp::init` copies it into
   mlp-core's load buffer, which is sized for the largest model mlp-core accepts (8192 parameters). The test model
   has 6,008 parameters.
2. **The field arrays are sized for heat.** The network build keeps `OWN_MAX` = 2048 and `LINK_MAX` = 512, sized
   for a 2D grid. The 67-48-48-8 network has 171 vertices in total.

## Options

Savings are for the network build unless noted. Linear memory comes in 64 KiB pages, so a saving only helps when it
crosses a page boundary.

| Option | Saving | Cost and risk |
|---|---:|---|
| A. mlp-core reads the weights in place from a `&'static [u8]` (no load buffer in `split-actor`) | about 64 KiB | A new mlp-core entry point beside `model_load`. Same arithmetic in the same order, so the bits do not change. `mlp-actor` keeps its load buffer, which `dyne_load_buf` needs. |
| B. `LINK_MAX` = 170, the firmware's limit per link (`board::MAX_LINK_VALUES`, one datagram) | about 32 KiB, **both builds** | A plan with more than 170 values per link is already refused by `board_configs`, so no board plan is lost. Simulator tests that use longer links in `split-actor` would need checking. |
| C. A smaller `OWN_MAX` in the network build (for example 256) | about 49 KiB | The network build could then not run large heat or wave plans. It would become a network-only build. |
| D. mlp-core's `small` feature for `IO_CAP` (256) | about 12 KiB | Its `PARAM_MAX` (2048) is too small for the test model, so this needs a separate setting for `IO_CAP` alone. |
| E. f32 weights (the `.dynm` format's f32 flag) | about 23.5 KiB (data segment) | A different model, so the outputs change. Bit-exactness still holds against mlp-core with the same f32 model. Whether erg's policies may use f32 weights is erg's decision, not dyne's. |
| F. Custom page sizes (#75) | up to the page's rounding loss | Depends on runtime support, outside this repository. |

Combinations, estimated:

- **A + B**: about 158 KiB, 3 pages (192 KiB).
- **A + B + C**: about 109 KiB, **2 pages (128 KiB), the same as the heat build**.
- **Heat build with B**: about 93 KiB, still 2 pages. Getting down to 1 page (64 KiB) would also need
  `OWN_MAX` = 1024, which lands at about 65 KiB, still just over one page.

## Recommendation

For the hardware day, nothing needs to change. The day records whether the network build loads (`heap(after-wasm)`
or `heap(wasm-fail)` in the boot log, see the #340 comment of 2026-12-16), and the free memory after Wi-Fi starts.
If it does not load on the boards on hand, **A + B** is the first step: it is bit-for-bit neutral and has no cost for
board plans. C is worth doing only if a 2-page network build is needed, and then as its own build feature. E is not
dyne's choice.

## Sources

- `crates/split-actor/src/lib.rs` (`OWN_MAX`, `LINK_MAX`, `SLOT_MAX`, `SCRATCH_CAP`, `State`).
- `crates/mlp-core/src/lib.rs` (`PARAM_MAX`, `IO_CAP`, `LOAD_CAP`, `Mlp`).
- `crates/dyne-split/src/board.rs` (`MAX_LINK_VALUES`, `FIELDS_BUILD_MEMORY`, `NETWORK_BUILD_MEMORY`).
- CI step 44 (`split-actor-mem`): the page counts 2 and 4.
- ESP32 Series Datasheet, "CPU and Memory": 520 KB SRAM
  (https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf).
