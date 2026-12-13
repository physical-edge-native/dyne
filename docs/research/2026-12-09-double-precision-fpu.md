# Microcontrollers with a double-precision FPU: what they would change for Dyne (issue #72)

*Research notes, 2026-12-09. Written by an AI assistant (Claude Code, the scheduled night run). Facts from outside
the repository are cited. Estimates are marked as estimates. Nothing here is decided; #72 asks for a comparison and
a decision.*

## The question

Every Dyne solver computes in 64-bit floating point (`f64`), because WebAssembly's `f64` gives the same bits on
every machine. The ESP32 (Xtensa LX6) and the ESP32-S3 have only a single-precision FPU, so each `f64` operation is
a software routine. The ESP32-C3/C6 have no FPU. Would a microcontroller with a hardware double-precision unit run
the current solvers faster, with the same bits?

## 1. Bits: a hardware unit keeps them, with three settings to check

IEEE 754 requires `+ − × ÷ √` to be correctly rounded. A hardware unit and a correct software routine (as on the
ESP32 today) therefore return the same bits. WebAssembly specifies exactly these operations, so the solvers' results
would stay bit-exact, provided three things hold:

1. **Subnormals are kept.** On Arm cores, flush-to-zero mode (`FPSCR.FZ`) must be off. It is off after reset on
   Cortex-M, but a vendor's start-up code can turn it on, and WebAssembly requires subnormals. This needs a check on
   the first board.
2. **Fused multiply–add is not introduced.** Cortex-M7 cores with the double-precision option have fused
   multiply–accumulate instructions ([Arm Cortex-M7 datasheet][m7]). WebAssembly 1.0 has no fused operation, so a
   runtime must not fuse `f64.mul` followed by `f64.add`.
   - **WAMR's interpreter** runs one opcode at a time, so the C compiler cannot fuse across them.
   - **For ahead-of-time compilation**, this is the same check that #74 needs.
3. **NaN bit patterns.** With Arm's "default NaN" mode on, every NaN result has one bit pattern. This is the
   question of #76 (canonical NaN bits), and the answer there applies unchanged.

The `f32` route of #71 changes results; this route does not. That is its main attraction.

## 2. Speed: limited by the interpreter, not only by the arithmetic

Measured in this repository:

- **The cost of an `f64` operation on the ESP32.** Each one is a software routine of "tens to over a hundred cycles".
  The classic interpreter adds about 10–30 cycles per instruction to fetch and dispatch it
  (docs/2026-11-11-esp32-interp-bench.md).
- **The whole mix** (measured with `recfuel --mix`, #295 / PR #296). The wave2d device build on a 41 × 41 patch
  executes about 348,000 WebAssembly instructions per step. The step takes 107.7–113.7 ms on a 240 MHz ESP32, with
  the state in external RAM (PSRAM) (docs/2026-11-17-wave2d-hw-day1.md). That is **about 74–79 cycles per
  instruction**, averaged over all instructions.

  **Correction (2026-12-09):** the first version of these notes said 180–190 cycles per instruction. It divided by
  wasmi's fuel (about 141,000 per step), which is not an instruction count.

**Shares of executed instructions** (CRCs match the recordings, so the counting did not change the computation):

| solver (device build) | instructions per step | `f64` arithmetic | `f64` compare | locals/constants | integer | memory | control |
|---|---|---|---|---|---|---|---|
| wave2d, 41 × 41 | about 348,000 | 4.6 % | 0.0 % | 55.8 % | 17.7 % | 10.1 % | 11.8 % |
| room shape (sdf2d), 36 × 27 | about 875,000 | 6.7 % | 2.5 % | 53.9 % | 12.2 % | 10.0 % | 14.0 % |

What a hardware unit could gain follows Amdahl's law. Only the `f64` share shrinks to a few cycles per operation;
the interpreter's dispatch and the integer, memory and local-variable work stay.

- **Wave solver.** About 16,000 `f64` operations per step. At an assumed 100–200 cycles each in software (the range
  above, including the interpreter's dispatch), that is about 6–12 % of the step's 26–27 million cycles. A free FPU
  at the same clock would make the step only about **1.1× faster**.
- **Room-shape solver.** Its `f64` share is larger (9 % with comparisons), so the ceiling is somewhat higher, but of
  the same order.
- **What would help more.** A 480 MHz core instead of 240 MHz gives about a factor of 2 on top, from the clock alone.
  Most of the time goes to the interpreter itself (local variables and constants are over half of the
  instructions). Ahead-of-time compilation (#73/#74) or WAMR's fast interpreter would help these solvers far more
  than a double-precision FPU.
- **Not measured:** `mlp-actor` (erg's policy). Its matrix products should have a much higher `f64` share, so a
  double-precision FPU may matter more there. It uses another interface and has no recording yet.

The same reasoning applies to the ESP32-S3: its single-precision FPU does nothing for `f64`. Espressif's own note
says double operations on cores with only a single-precision FPU "must still be emulated in software"
([Espressif, cores with FPU][espfpu]).

## 3. Candidate boards (facts found so far)

| Board | Core and FPU | Radio | Certified for use in Japan | Notes |
|---|---|---|---|---|
| ESP32-P4 boards | RISC-V, 400 MHz, **single-precision FPU only** ([Espressif][p4]) | none on chip | — | Does not help `f64`. |
| Raspberry Pi Pico 2 W (RP2350) | Cortex-M33, single-precision FPU, plus a Raspberry Pi **double-precision coprocessor** per core. With the C SDK, `double` arithmetic goes through it ([Cornell ECE4760][rp]) | 2.4 GHz Wi-Fi/Bluetooth | **Yes**: TAC certificate 020-240399, 2024-12-18 ([Raspberry Pi approvals, Japan][pico2wjp]) | Low cost. The coprocessor is not a standard FPU: it is reached through SDK routines. Whether WAMR's interpreter, built with the SDK's compiler settings, would use it for `f64` opcodes is **unverified**. Its cycle counts were not found in the sources read here. |
| Arduino GIGA R1 WiFi / Portenta H7 (STM32H747) | Cortex-M7 at 480 MHz, double-precision FPU, plus a Cortex-M4 ([Arduino][giga]) | Murata 1DX (Wi-Fi/Bluetooth) | **Not confirmed** in the sources read | Needs a look-up in the Ministry of Internal Affairs and Communications' certification database. |
| STM32H7 or i.MX RT1062 boards without radio (e.g. Teensy 4.x) | Cortex-M7, double-precision FPU | none | — | Would need a separate radio, so a second firmware design. |

**Runtime support.**
- WAMR lists THUMB among its supported targets, with Cortex-M7 among the tested cores, and it is available as a
  Zephyr module ([WAMR README][wamr], [Zephyr][wamrzephyr]).
- Dyne's firmware is ESP-IDF only today. A second target means a second network stack, a second over-the-air update
  path and a second CI build.

## 4. What this suggests (for the maintainer's decision; not a decision)

- **For the 2D solvers, the FPU is not the limit.** The `f64` share is 5–9 % of executed instructions (section 2),
  so the interpreter is what limits them, and #73/#74 (ahead-of-time compilation) matter more than the FPU. Measure
  `mlp-actor`'s share before deciding anything for erg's policies.
- **If a board is tried later**, the Pico 2 W is the cheapest certified option with a radio. Its double-precision
  coprocessor is non-standard, though, so the bits and the speed both need a check on the board. A Cortex-M7 board
  with a radio is the standard-FPU option; its certification for Japan must be confirmed first.
- **The goals of 2027-02-21 do not depend on this.** Buying a board is a level 2 decision. Per the 2026-12-09
  decision on erg's parts, hardware purchases for the project are gathered for February.

## Sources

- [m7]: Arm Cortex-M7 Processor Datasheet. https://www.arm.com/-/media/Arm%20Developer%20Community/PDF/Processor%20Datasheets/Arm-Cortex-M7-Processor-Datasheet.pdf
- [espfpu]: Espressif developer blog, "Cores with FPU" (2025-10). https://developer.espressif.com/blog/2025/10/cores_with_fpu/
- [p4]: Espressif, ESP32-P4 product page. https://www.espressif.com/en/products/socs/esp32-p4
- [rp]: Cornell ECE4760, RP2350 arithmetic. https://people.ece.cornell.edu/land/courses/ece4760/RP2350/arithmetic/index_arithmetic.html
- [pico2wjp]: Raspberry Pi, Pico 2 W Japan certificate. https://pip-assets.raspberrypi.com/categories/1090-approvals/documents/RP-007619-CF-1-rpi-pico2w%20Japan.pdf
- [giga]: Arduino, GIGA R1 WiFi documentation. https://docs.arduino.cc/hardware/giga-r1-wifi/
- [wamr]: WAMR build documentation. https://github.com/bytecodealliance/wasm-micro-runtime/blob/main/doc/build_wamr.md
- [wamrzephyr]: Zephyr, WebAssembly Micro Runtime module. https://docs.zephyrproject.org/latest/develop/manifest/external/wamr.html
- In this repository: docs/2026-11-11-esp32-interp-bench.md (cost of software `f64` and of the interpreter);
  docs/research/2026-12-07-single-precision.md (the `f32` alternative, #71);
  docs/research/2026-12-06-nan-bit-patterns.md (#76).
