# Single precision (f32) on the devices: what it could gain, what it costs, and how to find out (notes for #71)

Written by an AI assistant (Claude Code) in a scheduled night run on 2026-12-07, from the project's own timing records
(`docs/STATUS.md`), Espressif's documentation and forum reports found by web search, and arithmetic. Statements marked
*(snippet)* come only from search results and should be checked in the full text before any public use. #71 is a
proposal whose adoption is not decided; these notes are input for that decision.

## Question

The solvers compute in 64-bit floating point (f64). The ESP32's floating-point unit handles only 32-bit numbers (f32),
so every f64 operation runs in software. #71 proposes f32 variants of the solvers. How much faster could they be on
the devices, and what would change for accuracy and for the bit-exact checks?

## What is known

**Hardware.** Espressif's own explainer says that some of its cores have an FPU for single precision only, and that
double precision there is emulated in software, which is slower *(snippet: [Espressif, cores with FPU](https://developer.espressif.com/blog/2025/10/cores_with_fpu/))*.
The original ESP32 (Xtensa LX6) has a single-precision FPU *(snippet: [arXiv 2603.09333](https://arxiv.org/abs/2603.09333))*.
Whether the ESP32-S3 (LX7) and the RISC-V ESP32-C5 have an FPU, and of which width, was not confirmed in this search. On
a core with no FPU, f32 is emulated too, and the gain is smaller.

**Native speed, rough** *(snippets: [esp32.com, "Unexpectedly low floating-point performance in C"](https://esp32.com/viewtopic.php?p=31557))*:
forum measurements give about 60 ns for an f32 add, against 250–400 ns for an f64 add and 450–790 ns for an f64
multiply. That is a factor of about 4–12 per operation, in native C. These are forum figures with uneven methods.

**Dyne's own timing** (`docs/STATUS.md`, 2026-11-17): the 2D wave solver takes 107.7–113.7 ms per step on a
41 × 41 patch, interpreted by WAMR, with the state in external RAM (PSRAM). That is about **67 µs per grid point per
step**. The wave update needs about ten arithmetic operations per point, so roughly 6–7 µs per operation. That is far
more than even the slowest emulated f64 multiply above. **So arithmetic is probably not most of the step time.**
Interpreter dispatch and memory access in PSRAM are the likely larger parts.

**WebAssembly interpreter.** No benchmark was found that separates f32 from f64 in WAMR or wasm3 on an ESP32
*(snippets: [Intel, WAMR fast interpreter](https://www.intel.com/content/www/us/en/developer/articles/technical/webassembly-interpreter-design-wasm-micro-runtime.html);
[arXiv 2512.00035, WAMR and wasm3 on microcontrollers](https://arxiv.org/html/2512.00035))*. In an interpreter, every
instruction pays the dispatch cost whatever its type, so the native factor of 4–12 shrinks.

## Reading (level 0, an estimate to be measured)

- f32 is **unlikely to give the native 4–12×** on today's devices. With dispatch and PSRAM dominating, a gain somewhere
  between about 1.2× and 2× is more plausible.
- f32 halves the state's size. That helps twice: twice as much fits in internal RAM, and PSRAM traffic halves. Internal
  RAM is already tight (#82, #117), so the memory effect may matter as much as the arithmetic.
- Ahead-of-time compilation (#73, #74) attacks the dispatch cost, which looks like the larger part. f32 and
  ahead-of-time compilation would multiply each other's effect, so the order matters.

## Accuracy and the checks

- **Bit-exact checks still work.** f32 operations are IEEE 754 rounded like f64 ones, so a split f32 run equals a
  single-solver f32 run bit for bit, as #71 says. The comparison is f32 split against f32 single, never against f64.
  The NaN caveat of #76 applies in the same way (`docs/research/2026-12-06-nan-bit-patterns.md`).
- **Against f64**, the difference is rounding: f32 keeps about 7 significant digits against 16. In an explicit scheme
  that does not amplify errors (the heat scheme with r ≤ 1/2 in 1D, ≤ 1/4 in 2D), the accumulated rounding grows at most
  linearly with the number of steps. That is the residual bound already proven in `docs-site/theory.md` ("Proven":
  error ≤ initial error + n·δ), with δ the rounding per step. With δ near 6 × 10⁻⁸ of the field's size, 2,000 steps give
  at most about 10⁻⁴ of it. #71 asks for the tolerance to be written before measuring; this bound is a candidate.
- **Values that need f64.** Synchronised time stamps in µs (about 10¹² in a day) do not fit f32's 24-bit mantissa.
  Time stamps are already integers (i64) in the solvers, and must stay so. The shape solver's sentinel 10³⁰ fits f32
  (max about 3.4 × 10³⁸).

## How to find out cheaply (proposal; hands-on, for the coordinator)

The bench firmware (`bench-c5/`, used for #156) can host a microbenchmark before any solver is rewritten:

1. The same 5-point update on a 41 × 41 grid in four variants: f32 or f64, crossed with native C or the same kernel
   compiled to WebAssembly and run by WAMR.
2. Each with the state in internal RAM and in PSRAM.
3. Report µs per point per step for all 8 cases on the ESP32. Add the ESP32-S3 and ESP32-C5 if available, since their
   FPUs differ.

That table answers #71's question (f32 against f64 under the interpreter). It also gives the share of dispatch and of
memory, which #73/#74 (ahead-of-time compilation) and #82 (internal RAM) need. Estimated hardware time: about 1 hour,
with the bench firmware's existing build.

## Sources

- This repository: `docs/STATUS.md` (2026-11-17 timing), `docs-site/theory.md` (residual bound),
  `docs/research/2026-12-06-nan-bit-patterns.md`.
- [Espressif: cores with FPU](https://developer.espressif.com/blog/2025/10/cores_with_fpu/)
- [esp32.com: Unexpectedly low floating-point performance in C](https://esp32.com/viewtopic.php?p=31557)
- [arXiv 2603.09333](https://arxiv.org/abs/2603.09333) (ESP32 LX6 FPU description)
- [Intel: a fast WebAssembly interpreter design in WAMR](https://www.intel.com/content/www/us/en/developer/articles/technical/webassembly-interpreter-design-wasm-micro-runtime.html)
- [arXiv 2512.00035: WAMR and wasm3 on microcontrollers](https://arxiv.org/html/2512.00035)
- [Espressif DSP library benchmarks](https://docs.espressif.com/projects/esp-dsp/en/latest/esp32/esp-dsp-benchmarks.html) (f32 kernels, optimised against plain C)
