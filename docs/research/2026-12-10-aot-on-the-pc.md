# Ahead-of-time compilation of Dyne's solvers, checked on a PC (issue #301; for #73 and #74)

*Research notes, 2026-12-10. Written by an AI assistant (Claude Code, the scheduled night run). Measured on a Linux
PC (x86-64) with WAMR 2.4.6 and 2.4.0, and Ubuntu's LLVM 18.1.3. Nothing here was run on an ESP32.*

## Background

WAMR can compile WebAssembly ahead of time (AOT) into the target's machine code with `wamrc`.

- **Xtensa (ESP32, M1b, August 2026).** It failed: the `.aot` file loaded, then crashed at the first call
  (docs/2026-08-07-m1-report.md). Two different `.aot` files produced the identical crash, so the cause was placed in
  WAMR 2.4.0's Xtensa relocation code on the device, and the plan was to wait for an upstream fix (#74).
- **RISC-V (ESP32-C5/C6, #73).** It has not been tried; bench-c5 has an `aot` mode, but no `wamrc` was available.

## 1. AOT keeps the bits and is far faster on the PC

The tool is `bench-c5/tools/wamr_replay` (#300), linked against an AOT-only WAMR 2.4.6. It replays the same
recordings and mlp batches as for the interpreters, compiled with `wamrc --opt-level=3` for the host. Every CRC equals
the recording's, or `bench-c5/expected.txt`.

| solver | classic | fast | AOT | AOT ÷ classic |
|---|---|---|---|---|
| wave2d device build, 41 × 41 (per step) | 350 µs | 122 µs | 5.2 µs | 67× |
| room shape device build, 36 × 27 (per step) | 1,240 µs | 532 µs | 35.8 µs | 35× |
| erg's leg policy, mlp-actor on main | 427 µs | 191 µs | 12.2 µs | 35× |
| erg's leg policy, mlp-actor of #298 | 129 µs | 52 µs | 2.7 µs | 47× |

**The bits.** The host CPU has fused multiply–add, and LLVM still did not fuse WebAssembly's separate multiply and
add; the CRCs show it. This is the check that docs/research/2026-12-09-double-precision-fpu.md asked for.

**These ratios will not carry over to the ESP32.** The PC does `f64` arithmetic in hardware. On the ESP32 and the
ESP32-C5/C6, every `f64` operation stays a software routine under AOT, as it is in the interpreter.

- **Wave solver.** About 16,000 `f64` operations per step at an assumed 100–200 cycles is 1.6–3.2 million cycles. The
  rest of the work, about 330,000 interpreted instructions, would shrink to roughly a million native instructions or
  fewer. Against the classic interpreter's measured 26–27 million cycles per step, that suggests something like
  **5–10×**.
- **This is an estimate**, consistent with the earlier 3–8× in docs/2026-11-11-esp32-interp-bench.md, and only the
  hardware can confirm it.

## 2. Xtensa: still blocked

- **Compiler.** `wamrc` with Ubuntu's LLVM 18 crashes (segmentation fault) when targeting Xtensa. Upstream LLVM's
  Xtensa backend is probably incomplete for this use; M1b used Espressif's LLVM fork instead.
- **Loader.** Upstream WAMR has not changed `core/iwasm/aot/arch/aot_reloc_xtensa.c` since 2025-03 (a spelling fix).
  It is identical in 2.4.0 and 2.4.6. The fix M1b was waiting for has not appeared.

So #74 still needs either a fix written for WAMR's Xtensa relocation code, or a report upstream. Posting upstream is
an outward action, so it needs the maintainer's approval (the report drafted in M1b was never posted).

## 3. RISC-V (ESP32-C5/C6): compiles, and the loader provides every symbol

- **Compiles.** `wamrc --target=riscv32 --target-abi=ilp32 --cpu=generic-rv32 --cpu-features=+m,+a,+c` (bench-c5's
  `make_aot.ps1` settings) compiles every solver tried: wave2d, room shape, both mlp-actor builds, and heat1d. It does
  so with both WAMR 2.4.6 and 2.4.0.
- **Symbols.** The code calls libgcc's software `f64` routines (`__adddf3`, `__muldf3`, `__divdf3`, comparisons,
  conversions), plus `__umoddi3`, `sqrt`, `memcpy`/`memmove`/`memset` and two runtime hooks. Every one of them is
  registered in WAMR 2.4.6's RISC-V loader (`aot_reloc_riscv.c`, `aot_reloc.h`).
- **Bits.** The same routines serve the interpreter on the device. They are correctly rounded, as is `sqrt`, so AOT
  should give the same bits there too; the hardware check confirms it.

**A version trap.** The `.aot` file format is version 4 in WAMR 2.4.0 and version 5 in 2.4.6
(`AOT_CURRENT_VERSION`). The device rejects a file made by a different `wamrc` version.
- `bench-c5/main/idf_component.yml` asks for `espressif/wasm-micro-runtime: "^2.4.0"`, which allows any 2.4.x.
- The version actually used is in `bench-c5/dependencies.lock` on the PC that builds the firmware, which is not
  committed.
- Both `wamrc` versions can now be built in the cloud (LLVM 18 from the package manager), so the matching `.aot`
  files can be produced here once the version is known.

## 4. Suggestions

- **#73, hardware (bench-c5 was written for the XIAO ESP32C5 and already has an `aot` mode; whether a C5 is on hand
  is in the inventory).**
  1. Read the WAMR component version in `bench-c5/dependencies.lock` (or `managed_components/`).
  2. Make the `.aot` files with the matching `wamrc`; a cloud session can do this and commit them as bench-c5
     assets.
  3. Run `build.ps1 -Target esp32c5 -Mode aot`.

  It answers loading, speed, memory and bits. About 1 hour; a `hands-on` candidate for a hardware day.
- **Pinning.** Pin the component to one exact version in `idf_component.yml`, so the `.aot` files and the device
  always agree. This is a level 0 change for bench-c5. For `node-esp32` it changes what the devices run, so it is
  better raised with the coordinator.
- **#74 (Xtensa).** It stays blocked on WAMR's relocation code. Posting the M1b report upstream needs the maintainer.
- **For erg on the ESP32-S3 (Xtensa),** the fast interpreter (#300) is the available speed-up; AOT is not, until #74
  is solved.

## Sources

- WAMR tags `WAMR-2.4.0` and `WAMR-2.4.6`, https://github.com/bytecodealliance/wasm-micro-runtime:
  `core/iwasm/aot/arch/aot_reloc_xtensa.c` (history), `core/iwasm/aot/arch/aot_reloc_riscv.c`,
  `core/iwasm/aot/aot_reloc.h`, `AOT_CURRENT_VERSION`.
- In this repository: docs/2026-08-07-m1-report.md (M1b), bench-c5/README.md and bench-c5/tools/make_aot.ps1,
  docs/research/2026-12-10-wamr-fast-interpreter.md (#300), docs/research/2026-12-09-double-precision-fpu.md.
