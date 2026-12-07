# NaN bit patterns and "the same bits everywhere": when it matters for Dyne, and what to do (notes for #76)

Written by an AI assistant (Claude Code) in a scheduled night run on 2026-12-06 (UTC), from the WebAssembly
documentation, the runtimes' documentation found by web search, one measurement on the cloud machine, and a reading of
Dyne's code. Statements marked *(snippet)* come only from search results and should be checked in the full text before
any public use. #76 is a proposal whose adoption is not decided; these notes are input for that decision.

## Question

Dyne's acceptance rule is that a split computation gives the same bits as a single-solver one, on every platform. #76
notes that WebAssembly leaves the bits of a NaN ("not a number") result open. When can that break the rule, does it
matter for what Dyne computes, and what is the cheapest sound fix?

## What the standard says

- When an arithmetic instruction returns a NaN, its exact bits are not fixed by WebAssembly. What is guaranteed is that
  the result's fraction bits are not set unless they were set in a NaN input (apart from the quiet bit). For an
  operation with no NaN input, the sign bit is also open *(snippet: [WebAssembly nondeterminism](https://www.webassembly.org/docs/nondeterminism/))*.
- Hardware differs exactly there: x86 returns a NaN with the sign bit set, ARM one with it clear *(snippet:
  [WebAssembly design issue #1463](https://github.com/WebAssembly/design/issues/1463))*.
- Non-NaN results of the basic operations (+, −, ×, ÷, √) are fixed by IEEE 754 rounding and are the same everywhere.
  So the rule "same bits everywhere" holds for every result that is not a NaN.

## Measured here (2026-12-06, cloud machine, x86-64)

A small Rust program, with the values hidden from the compiler so the operations run on the processor:

| Operation | Bits |
|---|---|
| 0 / 0 | `fff8000000000000` (sign set) |
| ∞ − ∞ | `fff8000000000000` |
| √(−1) | `fff8000000000000` |
| Rust's constant `f64::NAN` | `7ff8000000000000` (sign clear) |

`wasmi`, the interpreter `dyne-sim` and `dyne-sim2d` use, is written in Rust; as far as I know (not checked in its
source) it carries out WebAssembly floating-point operations with Rust's own operations on the host. If so, I expect a NaN computed inside a solver to have the sign set on Linux and Windows (x86-64) and
clear on macOS on Apple silicon (ARM64; CI's `macos-latest`). The macOS side was not measured here. On the ESP32
(Xtensa, double precision in software), the pattern depends on the C library's software floating point. That was not
checked either.

## Runtimes

- **Wasmtime** has an opt-in setting that turns every NaN into one canonical NaN, at a cost on floating-point
  instructions *(snippet: [Wasmtime, deterministic execution](https://docs.wasmtime.dev/examples-deterministic-wasm-execution.html))*.
  Its compiler pass covers a fixed list of instructions, and a gap for `f32.demote_f64` was reported *(snippet:
  [Cranelift NaN canonicalisation source](https://docs.wasmtime.dev/api/src/cranelift_codegen/nan_canonicalization.rs.html))*.
- **wasmi** (Dyne's simulators) and **WAMR** (the devices): the searches found no equivalent setting. This is not proof
  that none exists; it should be checked in their source before #76 relies on a runtime option.

So a runtime switch cannot be the fix for Dyne today, because neither runtime Dyne uses is known to have one.

## When a NaN can appear in Dyne

- **In the solvers, only when something has already gone wrong**: a diverged explicit scheme (step too large) grows to
  infinity and then gives ∞ − ∞ = NaN, or an invalid input reaches √ or log. A correct run of the heat, wave, shape, IMU
  or vibration solvers produces no NaN. The vibration fit (`vib_core::locate`) refuses non-positive energies before
  taking a logarithm.
- **On the host, on purpose**: `dyne-sim2d` fills fields that a run has not computed yet with `f64::NAN`, and returns
  NaN for the mean of an empty list. `dyne-export` treats NaN as "not written" (VTK, OpenFOAM). These NaNs come from
  Rust constants, not from solver arithmetic, so they always have the same bits.
- **Between devices**: a NaN in a border value travels as its bits in the wire format. The neighbour's result is then NaN
  too, so the run is already lost.

**Consequence:** a NaN can only change *how a failed run is reported*, not whether a correct run passes. Today a run that
diverges on two platforms compares bits, so it reports "mismatch" when the truth is "both diverged". That is
misleading in a bug report, but it never turns a failure into a pass. CI is green on all three systems, which agrees
with no NaN occurring in the checked runs.

## Options for #76 (for the maintainer; not decided)

| Option | What changes | Cost | Effect |
|---|---|---|---|
| A. Say it | README / verification page: "the same bits for every result that is not a NaN; a NaN means the run diverged" | wording only (level 2) | states the rule precisely; matches the standard |
| B. Report NaN as its own outcome | the bit comparisons in `dyne-sim` / `dyne-sim2d` (and the replay hashes) first check for NaN and report "diverged at step k, device d" instead of a mismatch | small host change, no solver change | clearer failures; no change to passing runs |
| C. Canonicalise on the host | before comparing or hashing, every NaN is replaced by one pattern | small host change | two diverged runs compare equal; hides *where* they differ, so weaker than B for debugging |
| D. Canonicalise in the solvers | each solver turns NaN into one pattern before exchange and output | every solver, on every device | costs device time on every value; not worth it for a case that already means failure |
| E. Runtime option | switch on canonicalisation in the runtime | needs wasmi and WAMR support (not found) | not available today |

**Recommendation:** A and B together. A states the rule as the standard allows it. B makes the failure case
explicit and gives #76 its cross-platform test: a solver forced to diverge must report "diverged" on Linux, macOS and
Windows, instead of an unpredictable mismatch. C and D add work without making any correct result more reproducible.

## What a test for B could look like

- A WebAssembly test solver, or an existing one with a step size above its stability limit (for the heat solver,
  r > 1/2 in 1D), run split and single in `dyne-sim`.
- Pass if both report "diverged" at the same step on all three CI systems, and the first NaN's step and device are
  printed. A normal run must stay bit-exact, unchanged.

## Sources

- [WebAssembly: nondeterminism](https://www.webassembly.org/docs/nondeterminism/)
- [WebAssembly design issue #1463, on NaN nondeterminism](https://github.com/WebAssembly/design/issues/1463)
- [Wasmtime: deterministic Wasm execution](https://docs.wasmtime.dev/examples-deterministic-wasm-execution.html)
- [Cranelift NaN canonicalisation pass (source)](https://docs.wasmtime.dev/api/src/cranelift_codegen/nan_canonicalization.rs.html)
- Measured on the cloud machine: a 10-line Rust program, x86-64, 2026-12-06.
- This repository: `crates/dyne-sim2d/src/main.rs` (NaN as "not computed yet"), `crates/dyne-export` (NaN as "not
  written"), `crates/vib-core/src/lib.rs` (energies checked before logarithms).
