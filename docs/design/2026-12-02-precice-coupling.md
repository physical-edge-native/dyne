# Coupling Dyne to other solvers through preCICE: binding, first case and its pass criterion

- Date: 2026-12-02
- Issue: #237 (step 2 of 4). Research note: `docs/research/2026-12-01-precice-coupling.md` (step 1, merged).
- Status: **proposed**. The licence question (below) is for the maintainer; the rest is written before any
  implementation, so that step 3 has a stated target.
- Written by an AI assistant (Claude Code).

## What was decided (proposed)

1. **Binding: the Rust `precice` crate 3.4.x with preCICE 3.4.x**, pinned together.
   - Dyne's native solvers (`crates/dyne-native`) are Rust. A participant written in Rust runs the same computation
     parts as the bit-exact checks, with the same bits.
   - The crate is maintained by the preCICE project, and its version follows the library's. It finds the library
     with `pkg-config`.
2. **A separate crate, `crates/dyne-precice`, that is not a member of the default workspace.**
   - It is not in the root `Cargo.toml`'s `members`, and it has its own `[workspace]` table and `Cargo.lock`, as the
     WebAssembly solvers do.
   - `cargo build`, `cargo test --workspace`, the WebAssembly solvers and the device firmware never need preCICE,
     MPI or `pkg-config`.
   - It depends on `dyne-native` and `dyne-wire` by path.
3. **A preCICE participant is a tool on the PC, never a device.** The devices and their wire format are not changed.
4. **First coupled case: Dyne with Dyne, the native 2D wave solver split in two, parallel-explicit coupling.**
5. **The pass criterion is bit-exact** (below), checked in `scripts/ci-check.sh` on Linux only.
6. **No contract in pena-meta's `contracts.md` changes.** The values carried by preCICE are the same `f64` border
   values as Dyne's border messages. preCICE is an optional transport on the PC, not a new exchange format between
   repositories.

## The first case

**Problem.** The 2D wave problem of `crates/dyne-native` (`Wave2dProblem`), the one the native solver and
`crates/wave2d-actor` already agree on bit for bit:
- 41 × 41 points, 200 steps;
- split 2 × 1 with `decomp::Decomposition` into a left block and a right block;
- one interface, border width 1.

The size is small so that the CI step takes seconds.

**Participants.** One binary, `dyne-precice-wave2d`, started twice:
- with `--participant Left` for the left block;
- with `--participant Right` for the right block.

Each runs one `Wave2dPatch` through Dyne's usual patch interface (`PatchSolver`: `outbox`, `inbox`, `step`).

**Meshes and data.**
- Each participant has one mesh: the points of its own border column at the interface, with their coordinates.
  The two meshes are identical, point for point.
- Each participant writes one scalar data field, `Border-Left` or `Border-Right`: the `f64` values of its outbox
  message for that face, taken from the message's payload (`dyne-wire`, `IFACE_BAND`).
- Each reads the other side's field.
- Mapping: `nearest-neighbor`, consistent, between the identical meshes, so each value is copied to the same point.

**Order of one step.** It is the same order as Dyne's own runners, so that the computation is unchanged:
1. Initialisation:
   - both participants write their step-0 border values;
   - both exchanges are configured with `initialize="true"` in the coupling scheme, so they are exchanged during
     `initialize()` (in preCICE 3 the participant checks `requires_initial_data()` before writing them).
2. For each step s:
   1. read the other side's border values;
   2. rebuild the inbox message for step s, with the header fields the neighbour's own message would have
      (`dyne-wire`), and pass it to `inbox`;
   3. `step`;
   4. take the border values from `outbox` and write them;
   5. `advance(dt)`.
3. The coupling scheme is **parallel-explicit**, with a time-window size equal to the solver's dt and
   `max-time-windows` = 200. It is a single exchange per window, with no iteration or acceleration.
4. Communication between the participants is preCICE's sockets on the loopback interface.

**Output.** Each participant writes its final block and the CRC-32 of it (`dyne_native::field_crc32`).

## Pass criterion (written before the run)

**Bit-exact.** Each participant's final block must equal, byte for byte, the same block of the single-solver run of
the whole problem:
- `run_single` of the whole problem, cut into blocks;
- equivalently, the same block of `run_threaded` with the same decomposition.

The check compares the bytes of the fields, not only the CRCs.

Why bit-exact is possible:
- explicit coupling exchanges each border once per step, in a fixed order, like Dyne's runners;
- the mapping between identical meshes copies values;
- the solver's arithmetic is unchanged.

**If bit-exactness fails**, the cause is in the transport. For example, preCICE might pass data through single
precision, or the nearest-neighbour mapping might not be a pure copy, which the research note listed as a guess to
confirm. In that case:
- the case is reported as failed, with the largest difference and where it occurs;
- the transport is fixed or the cause is documented;
- the criterion is **not** loosened to a tolerance for this case.

A tolerance belongs only to cases where the two sides compute differently, such as OpenFOAM (below).

## Later cases (not in step 3)

- **OpenFOAM** through its preCICE adapter: Dyne writes `Temperature` on the shared boundary and OpenFOAM writes
  `Heat-Flux` back.
  - It cannot be bit-exact (different meshes and methods).
  - It gets its own design record, with a tolerance against a reference (for example the same problem in OpenFOAM
    alone) and the reason for that tolerance, stated before the run.
  - It needs a heat solver on the Dyne side in `dyne-native` first (today it has the 2D and 3D wave solvers only).
- **Implicit coupling** only if a later case needs it. It gives up bit-exactness against a single solve (see the
  research note, section 4).

## Checks without hardware (step 4)

- `scripts/ci-check.sh` gets a step that builds `crates/dyne-precice` and runs the first case:
  - it runs when `pkg-config --exists libprecice` succeeds;
  - it is skipped with a note otherwise;
  - it is required when `REQUIRE_PRECICE=1`.
- In the CI workflow, the Linux job installs preCICE 3.4.x from the Ubuntu `.deb` on preCICE's GitHub releases and
  sets `REQUIRE_PRECICE=1`. macOS and Windows skip the step, and the step says so.
  - This changes `.github/workflows/ci.yml`, so it is a separate pull request for the maintainer to approve.

## Question for the maintainer (level 2): licence

preCICE and its Rust binding are under LGPL-3.0; some adapters, including OpenFOAM's, are under GPL-3.0. Dyne is
MIT OR Apache-2.0.

| Option | What it means |
|---|---|
| **A. Optional crate, linked dynamically (recommended)** | `crates/dyne-precice` links the system's `libprecice` at run time. The crate's own code stays MIT OR Apache-2.0. LGPL allows this use. No preCICE code is copied into Dyne. The crate's README states the licences of what it links. The OpenFOAM adapter is a separate program that the user installs; Dyne does not distribute it. |
| B. Keep preCICE out of this repository | The adapter lives in a separate repository under its own licence. Dyne stays free of any LGPL dependency, even optional ones, at the cost of one more repository (a new repository is itself a level-2 decision). |
| C. Do not couple through preCICE | Keep only the file export to OpenFOAM (`dyne-foam`). This undoes the 2026-12-01 decision. |

Recommendation: **A**. It keeps the default build and the devices free of preCICE. It is how other permissively
licensed projects use LGPL libraries. It does not need a new repository. This record is not legal advice; the
maintainer decides.

## Options considered

- Binding: **Rust (chosen)**, C/C++ (would need a C shim around Dyne's Rust solvers), Python (would need Python
  bindings of the solvers and could not reuse the bit-exact Rust path directly).
- Placement: **separate crate outside the default workspace (chosen)**, or a cargo feature of `dyne-native` (simpler,
  but `cargo test --workspace --all-features` would then need preCICE).
- First case: **Dyne–Dyne, explicit, bit-exact (chosen)**, or OpenFOAM first (needs a heat solver, the adapter and a
  tolerance; harder to tell transport errors from model differences).
