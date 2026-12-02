# Coupling Dyne to other solvers through preCICE

Research note for GitHub issue #237 (step 1). Written by an AI assistant (Claude Code) on 2026-12-01 (UTC) in a scheduled
run. The maintainer decided on 2026-12-01 that Dyne should couple to other solvers through preCICE
(pena-meta#41). Finishing by 2027-02-21 is not required, and this work comes after the goals of #205.

**How this was researched.** The sources were web searches of preCICE's documentation pages, the `precice` crate
on docs.rs and lib.rs, and the OpenFOAM adapter's overview page. They were read as search summaries, not checked
line by line against the source code. In what follows:
- *Docs* marks what the preCICE documentation states;
- *Derived* marks a consequence worked out for this note;
- *Guess* marks a judgement not yet checked by running anything.

Every *Docs* item should be checked again against the version installed when the design record (step 2) is
written.

## 1. How preCICE couples solvers

- **Library, not a framework** (*Docs*). Each solver links the preCICE library and calls it at the start and end of
  each time step. There is no central server: the participants talk to each other directly (peer to peer). Each
  solver keeps its own time loop, and preCICE tells it how long the next step may be and when to exchange data.
- **Participants, meshes, data** (*Docs*). The configuration is an XML file shared by all participants. It names:
  - the participants;
  - each participant's meshes (point clouds on the coupling surface or volume);
  - the data on them (scalar or vector, for example temperature or heat flux);
  - which participant writes and which reads each data field;
  - how data moves between non-matching meshes (mapping: nearest neighbour, nearest projection, radial basis
    functions).
- **Coupling schemes** (*Docs*). A scheme is serial or parallel, and explicit or implicit.
  - Serial: the second participant waits for the first in each time window (staggered).
  - Parallel: both compute the same window at the same time, then exchange.
  - Explicit: one exchange per time window.
  - Implicit: the window is repeated until a convergence measure is met, usually with an acceleration method;
    the documentation recommends parallel-implicit with acceleration for strongly coupled problems.
- **Version 3** (*Docs*) adds waveform iteration and the exchange of sub-steps, for participants with different
  time step sizes. The current release found was 3.4.x.

## 2. Bindings Dyne can use

| Binding | Status found | Fit for Dyne |
|---|---|---|
| C++ (native API) | the library itself | needs a C++ build in Dyne's tools |
| C, Fortran | maintained by the preCICE project | no gain over Rust |
| Python (`pyprecice`, PyPI and conda-forge) | maintained; needs the core library installed first (or conda) | quick prototypes; Dyne's PC tools are Python |
| **Rust (`precice` crate, github.com/precice/rust-bindings)** | maintained by the preCICE project. Version 3.4.0 tracks preCICE 3.4 (the first two parts of the version follow preCICE). Uses `pkg-config` to find the installed library, Rust naming (`read_data`), slices for data. | **recommended**: Dyne's native solvers (`crates/dyne-native`) are Rust, so a coupled participant can reuse the same computation parts with the same bits |

*Docs:* some older docs.rs builds of the crate failed and its README examples have typos, so the design record
should pin a version and test it in CI.

## 3. What a Dyne participant would exchange

- **First case (proposed): Dyne with Dyne** (*Derived*). Two participants, each a `dyne-native` run of one half of a
  2D heat problem. They exchange the values at their interface through preCICE, with matching meshes and
  nearest-neighbour mapping (a copy of the values). Dyne's own rule is that neighbours exchange the border values
  of the previous step, once per step, with no iteration. That matches a **parallel-explicit** scheme with the
  time window equal to Dyne's step.
  - If so, the coupled result can be compared with the single-solver result **bit for bit**: Dyne's usual
    criterion (CLAUDE.md rule 6).
  - It also needs no third-party solver in CI.
  - *Guess:* the mapping copies `f64` values unchanged. This must be confirmed, including that preCICE does not
    pass data through single precision anywhere.
- **Then OpenFOAM** (*Docs*). The OpenFOAM adapter (for OpenFOAM.com and OpenFOAM.org releases) exchanges
  `Temperature`, `Heat-Flux`, `Heat-Transfer-Coefficient` and `Sink-Temperature` on face centres, for both flow
  solvers and simple ones such as `laplacianFoam`. A natural case is the room's temperature field (Dyne) next to an
  OpenFOAM domain:
  - Dyne writes `Temperature` on the shared boundary;
  - OpenFOAM writes `Heat-Flux` back (the usual Dirichlet–Neumann split of conjugate heat transfer).
  - Different meshes and numerical methods mean this case cannot be bit-exact. Its criterion is a tolerance
    against a reference (for example the same problem in OpenFOAM alone), stated with its reason before the run.
- **In Dyne's terms** (*Derived*): the shared surface is a **boundary** of the region the devices compute (pena-meta
  `glossary.md`), and boundary conditions close the computation there. preCICE supplies those boundary values
  from the other solver. A preCICE participant is not a device of Dyne: it is a tool on the PC, like the existing
  exports.

## 4. Explicit or implicit, and bit-exact checks

- **Explicit coupling keeps Dyne's checks** (*Derived*). One exchange per window, in a fixed order, so the result is
  deterministic given the same inputs and mapping, and comparable bit for bit with a single solve when the split is
  Dyne's own split.
- **Implicit coupling** repeats windows until a tolerance is met, and acceleration methods (quasi-Newton) involve
  least-squares solves (*Docs/Derived*). The result then depends on the convergence threshold and the floating-point
  order inside preCICE. Bit-exactness against a single solve is lost; at best runs are repeatable on one machine
  (*Guess*). Use implicit coupling only where needed: the OpenFOAM heat case is weakly coupled when the solid side
  is Dyne's air temperature, and explicit coupling may be stable enough (*Guess*, to be checked).

## 5. Installing preCICE (for CI and users)

| OS | Route found (*Docs*) | CI use |
|---|---|---|
| Linux (Ubuntu LTS) | `.deb` packages published on preCICE's GitHub releases (Ubuntu itself does not package current versions); Spack | yes: GitHub Actions can download the `.deb` |
| macOS | Homebrew formula `precice` (`brew install precice`); Spack | possible, slower |
| Windows | MSYS2 package (community maintained), or WSL with Ubuntu | not planned for the first case |

The issue asks for Linux at least. *Proposal:* the coupling check runs on Linux only, says so, and is skipped
elsewhere with a note, like the optional MuJoCo check.

## 6. Keeping preCICE optional

- A separate crate (for example `crates/dyne-precice`) that is **not** a default member of the workspace, or a cargo
  feature that is off by default. Then `cargo build`, `cargo test --workspace` and the devices' builds never need
  preCICE, MPI or `pkg-config`.
- The devices are never involved: the participant runs on the PC with the native solvers.
- `scripts/ci-check.sh` gets a step that runs the coupled case when `pkg-config --exists libprecice` succeeds,
  is skipped otherwise, and is required when a variable such as `REQUIRE_PRECICE=1` is set, as other optional
  checks are.

## 7. Questions for the design record (step 2) and the maintainer

1. **Licence** (*Docs*): preCICE and its bindings are LGPL-3.0 (sources differ on "or later"); some adapters are
   GPL-3.0.
   - An optional tool that links preCICE dynamically and is not part of Dyne's default build seems compatible with
     Dyne's MIT OR Apache-2.0 licence, as LGPL allows linking.
   - Licences are a level-2 decision, so the design record should state this and ask the maintainer to confirm it.
2. **Crate placement:** a separate crate outside the default workspace members (recommended), or a feature of
   `dyne-native`.
3. **First case:** Dyne–Dyne parallel-explicit with a bit-exact criterion (recommended), before any OpenFOAM case.
4. **Version pin:** preCICE 3.4.x with `precice` crate 3.4.x, installed from the Ubuntu `.deb` in CI.

## Sources

- preCICE documentation: coupling schemes (precice.org/configuration-coupling), XML reference
  (precice.org/configuration-xml-reference), installation overview and packages (precice.org/installation-overview,
  precice.org/installation-packages), Rust bindings (precice.org/installation-bindings-rust), licence
  (precice.org/fundamentals-license), OpenFOAM adapter (precice.org/adapter-openfoam-overview).
- `precice` crate: docs.rs/crate/precice (versions 2.5.0 to 3.4.0), lib.rs/crates/precice.
- `pyprecice`: pypi.org/project/pyprecice, anaconda.org/conda-forge/pyprecice.
- Homebrew: formulae.brew.sh/formula/precice.
