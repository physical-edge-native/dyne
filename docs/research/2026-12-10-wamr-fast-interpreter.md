# WAMR's fast interpreter for Dyne's solvers, measured on a PC (issue #299)

*Research notes, 2026-12-10. Written by an AI assistant (Claude Code, the scheduled night run). Measured on a Linux
PC (x86-64, 4 cores) with WAMR 2.4.6. Nothing here was run on an ESP32.*

## Why look at it

`recfuel --mix` (#295) counted what the solvers execute:

- **Interpreter work dominates.** Local-variable reads and writes plus constants are 53–61 % of the executed
  WebAssembly instructions. `f64` arithmetic is only 3–9 %.
- **This is the overhead the fast interpreter removes.** WAMR's fast interpreter pre-processes the code into its own
  form, so that most `local.get` / `local.set` / constant instructions are not executed one by one.
- **It has never been measured for Dyne.** On 2026-11-11 the fast interpreter could not load the room-shape solver on
  the ESP32 (docs/2026-11-11-shape-speedup.md §6), and the cause was not recorded. The same day, WAMR's
  reference-types option was enabled in the firmware's settings for another loading error ("zero byte expected").

## 1. Loading: every solver loads in the fast interpreter

`iwasm` built with `WAMR_BUILD_FAST_INTERP=1` and `WAMR_BUILD_REF_TYPES=1` loads, and runs an export of, each of
these bench-c5 assets (the single-precision room-shape and heat1d builds were not tried):

- the room-shape solver: the current build, the build without the standard library's `sqrt`, and the build from
  before the 2026-11-13 speed-up;
- the wave solver;
- both mlp-actor builds.

The 2026-11-11 failure was therefore not caused by the solver files. Two likely causes remain, neither checked:

- reference types still being off at the time;
- the fast interpreter's larger memory use on the device (it keeps a pre-processed copy of the code).

The hardware day can tell: build `bench-c5 -Mode fast` with the current settings and see whether it loads.

## 2. Speed: the fast interpreter is 2.2–2.9× faster here, with the same bits

**What was timed.** The tool is `bench-c5/tools/wamr_replay` (this pull request). It replays the same calls a device
makes: bench-c5's recordings, made with `dyne-sim2d --dump-node`, and mlp-actor batches with bench-c5's inputs.

**How.** Each time is the best of 6–100 runs, and two separate rounds agreed within 1 %. Every result has the same
CRC as the recording or as `bench-c5/expected.txt`, in both modes.

| solver | classic | fast | fast ÷ classic |
|---|---|---|---|
| wave2d, device build, 41 × 41 patch (per step) | 350 µs | 122 µs | **2.9×** |
| room shape, device build, 36 × 27 patch (per step) | 1,240 µs | 532 µs | **2.3×** |
| erg's leg policy, mlp-actor on main (per inference) | 427 µs | 191 µs | **2.2×** |
| erg's leg policy, mlp-actor of #298 (per inference) | 129 µs | 52 µs | **2.5×** |

**Combined with #298.** The faster weight loop of #298 (same bits) and the fast interpreter together make erg's leg
policy **8.2× faster** than main on the classic interpreter: 427 → 52 µs on this PC.

## 3. What this could mean on the board (estimates, unverified)

**Assumption.** The figures below assume the PC's ratios between modes carry over to the ESP32. That is not known:
the cost of dispatch, and how much the fast interpreter saves, depend on the core and on memory speed.

- **erg's policy.** The leg policy was estimated at about 120 ms per inference on main with the classic interpreter
  (#156; from about 394,000 instructions at the 74–79 cycles per instruction measured for wave2d on a 240 MHz ESP32).
  Divided by 8.2, that is about **15 ms**, inside erg's 20 ms period. With #298 alone and the classic interpreter it
  is about 40–45 ms.
- **2D solvers.** The wave step measured at 107.7–113.7 ms on hardware (2026-11-17) would become about 37–39 ms with
  a 2.9× gain. The room-shape step would gain about 2.3×.
- **Memory.** The fast interpreter uses more RAM. bench-c5 reports `heap_used` per mode, so the hardware day
  measures it too. For the devices that also run Wi-Fi, internal RAM is the limit (#82).

## 4. Suggestions (level 0 unless marked)

- **On the hardware day (#156):** flash `bench-c5 -Mode fast` as well as `-Mode classic`. Record:
  - whether each solver loads;
  - the time per inference or step;
  - `heap_used`;
  - the CRCs.

  It adds about 30 minutes per board.
- **If the fast interpreter loads and the ratios hold,** switching `node-esp32` to it is a firmware setting change.
  It needs the memory check above first; changing what the devices run would be a level 1 question.
- **Ahead-of-time compilation (#73/#74)** can be compared with the same tool by linking an AOT-enabled WAMR on the
  PC. That needs `wamrc` (LLVM) and was not tried here.

## Sources

- WAMR 2.4.6, https://github.com/bytecodealliance/wasm-micro-runtime (tag `WAMR-2.4.6`); build options as in
  `bench-c5/tools/wamr_replay/README.md`.
- In this repository: `bench-c5/tools/recfuel --mix` (#295); docs/research/2026-12-09-double-precision-fpu.md
  (cycles per instruction on the ESP32); docs/2026-11-17-wave2d-hw-day1.md (wave step time on hardware);
  docs/2026-11-11-shape-speedup.md (the fast-interpreter loading failure).
