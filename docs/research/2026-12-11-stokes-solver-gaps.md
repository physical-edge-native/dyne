# Can stokes use Dyne's heat and wave solvers for its first comparison? (issue #316)

*Notes, 2026-12-11. Written by an AI assistant (Claude Code, the scheduled night run). The maintainer's decisions of
2026-12-11 ask dyne to "make sure stokes can use dyne's heat and wave solvers for its first comparison". stokes's
proposed set-up is in physical-edge-native/stokes `docs/research/2026-12-02-state-of-the-field-and-first-comparison.md`
(read at its commit `8815f8a`); its numbers are placeholders that stokes fixes in its design record.*

## What stokes's first comparison needs, and what Dyne has (main, 2026-12-11)

| Need (stokes) | 2D heat (`crates/heat2d-actor`) | 2D waves (`crates/wave2d-actor`, `dyne-native` `wave2d`) |
|---|---|---|
| Explicit scheme at r = 0.2 (heat) / Courant 0.5 (waves) | yes | yes |
| Split over regions, equal to one domain bit for bit | yes (`dyne-sim2d`, CI) | yes (`dyne-sim2d`, `dyne-native`, CI) |
| **Source terms**: Gaussian sources that move and switch on and off (heat); oscillating point sources that switch (waves) | **no** | **no**: only initial conditions (sine mode, Gaussian bump, cosine mode) |
| Boundary: heat with fixed temperature on *part* of the boundary and insulated elsewhere; waves absorbing | **partly**: fixed value or zero gradient per *whole face* only | absorbing: yes (first-order Engquist–Majda, per face) |
| Random smooth initial field (a few low Fourier modes) | no (initial values can be set point by point through `dyne_set`) | sine/cosine modes and a Gaussian only |
| **Nudging** toward sensor readings | yes (`dyne_observe`, `--temp-sensors` in `dyne-sim2d`) | **no** |
| Grid 128² and 256² (one domain, and per region) | per region: full build yes; device ("small") build at most 48 points per side | same |
| Field after every step, for training data (2000 steps × 1200 trajectories) | final field only (`--vti`); no per-step output of heat or wave fields | final field; `dyne-native` can return the field per step from Rust |
| Callable from stokes's own code (likely Python) | as WebAssembly, through any runtime (wasmtime from Python works, as `bench_ref.py` does); no Python helper | same; `dyne-native` from Rust only |

## The smallest additions that close the gaps

Each is an addition that keeps the existing solver interface and its bits unchanged when unused. Per the
cross-repository rules, additions that change no contract are proposed in dyne directly.

1. **Source terms in both solvers.** One source table per device, set through `dyne_cfg`-style calls. Each source
   has:
   - its position, or a start and a velocity;
   - a strength, a Gaussian width or a point, and a frequency for waves;
   - on and off steps.

   Each device evaluates the sources at its own points from the global step and global coordinates, so a split run
   stays equal to the single-domain run bit for bit. This is the main gap.
2. **Boundary type per boundary point** (or per face segment) in the heat solver, so that part of a face can be fixed
   and the rest insulated.
3. **Nudging in the wave solver.** Assimilation for waves needs a rule. The heat solver's `u ← u + γ(y − u)` on the
   displacement alone breaks the energy balance, so the wave rule (displacement only, or displacement and velocity)
   should be decided in the issue, with a check.
4. **Per-step field output** in `dyne-sim2d` for heat and waves (`--field-every N --field-dir`, as the shape solver
   has `--snapshot-every`). This lets stokes generate its training data with Dyne's reference solvers and check its
   V1 condition (split equals single domain) against them.
5. **A small Python helper** that loads the solvers' WebAssembly with wasmtime and steps them. It reuses what
   `bench_ref.py` and `field1d_compare.py` already do. Alternatively, stokes runs `dyne-sim2d` as a command and reads
   its files; that needs only item 4.

**Not needed from Dyne:** the learned arms, the training, and the metrics are stokes's.

**Dyne's mixed-solver error bound** (#197; `docs/research/2026-12-11-mixed-solver-stability.md`) covers stokes's V8
condition for heat as stokes wrote it. For waves it would need the energy-norm version.

## Suggested order

Item 1 first (both fields are unusable without sources), then item 4 (training data and the V1 check), then items 2
and 3, then item 5 if stokes wants it. Items 1 and 4 are about a day of desk work each, with tests in CI; none needs
hardware.

## Open question for stokes

Which interface stokes prefers: a command that writes files (item 4 alone), or calling the solvers from Python (item 5).
It decides how much of item 5 is worth doing. This is asked in the issue for stokes, not decided here.
