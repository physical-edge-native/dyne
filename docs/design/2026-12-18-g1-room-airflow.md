# G1: a room's 3D airflow with a classical solver, over 6 GB of state, without a GPU

> **Goal labels retired (2026-12-27, #567).** The goals G1 to G7 of #205 were retired; this work now belongs to stage 2 of the dyne-split rework (#561: the whole device map: capacity, device kinds, traffic), with the cross-split checks under stage 0 (determinism). The text below is unchanged.

- Date: 2026-12-18
- Issues: #487 (G1), #486 (devices' placement and physics in the split decision), #205 (goals for 2027-02-21)
- Decided by: the goal and its acceptance conditions are the maintainer's (pena-meta
  `decisions/2026-12-18-dyne-structure-and-placement-goals.md`, section 2, G1). The method, sizes, hypotheses and
  pass conditions below are a proposal for the coordinator's review (level 1). The maintainer can overrule them.
- Status: design, written **before** building, as the decision requires (section 5).
- Written by an AI assistant (Claude Code).

## Question

Can a physics computation larger than a mid-range GPU's memory run to the end on the small computers at hand? Here
"small computers at hand" means a PC's CPU, and a coarse version on 16 ESP32 boards. The computation is split into
regions by its structure and the devices' placement, and it must give the same bits however it is split. Next to
that, what does a split that uses the walls and the devices' places change against a general split and against one
central machine?

## 1. The computation

- **Method: the lattice Boltzmann method on a D3Q19 lattice with the BGK collision** (a single relaxation time). This
  is the 3D grid with 19 velocity directions per cell. Walls use half-way bounce-back, the vent is a fixed-velocity
  inlet, and the opening is a fixed-density outlet. All arithmetic is in f64, in an operation order fixed and written
  down in the solver, as `dyne-native`'s `wave3d` does.
- **Why this method**:
  - every update reads only the cell and its neighbours from the previous step, so a split needs only a one-cell
    border exchange;
  - there is no global solve, so the bits do not depend on how the domain is cut;
  - the existing border exchange with `k` layers (`dyne_native::halo`) and the threaded patch runner carry over.
- **Room**:
  - a 6.72 m × 4.80 m × 2.40 m room;
  - a 1.5 cm grid, which gives **448 × 320 × 160 = 22 937 600 cells**;
  - an interior partition wall with a doorway, two box obstacles (furniture), one ceiling vent and one opening.
- **State**: 19 f64 populations, in two copies (old and new), are 304 bytes per cell. The grid holds
  **6 973 030 400 bytes**, plus one byte per cell for the solid mask. The 6144 MiB (6 GiB) of the GPU at hand, a GTX 1660 SUPER, is 6 442 450 944 bytes,
  so the condition "larger than 6 GB" holds with about 8 % to spare, whichever way 6 GB is read.
- **Physics, honestly**: the viscosity is raised so the BGK collision stays stable (relaxation time τ ≥ 0.51, lattice
  velocity ≤ 0.05). The flow is laminar and far below real air's Reynolds number. This is a demonstration of solver
  scale and splitting, **not a validated prediction of indoor air**. That limit is stated wherever G1's result is
  shown.
- **Solver check against an analytic solution** (tolerance stated first, under CLAUDE.md rule 6):
  - the problem is fully developed flow in a square duct, against its series solution;
  - over three grid spacings, the observed order of the error must lie between **1.8 and 2.2**;
  - the basis: the BGK method with half-way bounce-back on walls aligned with the grid is second-order accurate in
    space (Krüger et al., *The Lattice Boltzmann Method*, Springer 2017, sections 5.3 and 4.5).

## 2. How it runs on a PC without a GPU

- **Regions and a work queue.** The domain is split into regions. One task is "advance region r from step n to step
  n + k" with `k`-layer borders (temporal blocking). A task becomes ready when its neighbours have reached step n.
  Worker threads take ready tasks from a queue. Results do not depend on queue order, because each task is a pure
  function of its inputs and the old and new copies are kept apart.
- **Memory.** The run stays in memory if the PC has about 7.5 GB free. Otherwise the regions are kept on disk, and
  temporal blocking cuts the disk traffic by a factor of `k`. Streaming every region every step would move about
  14 GB per step, which is too slow for thousands of steps. Which applies depends on the PC's RAM, an open question
  answered from dyne-private's equipment list (section 7).
- **Length.** 2000 steps, as a recorded run. Time is recorded but is not a condition. A rough estimate at 50 million
  cell updates per second is 15 minutes in memory.

## 3. The coarse version on 16 ESP32 boards

- **Grid**: 32 × 16 × 12 cells (6144), with the same walls scaled down. It is split 4 × 4 in the floor plane, so
  each board holds 8 × 4 × 12 cells: about 117 KB of state plus borders.
- **Solver**: a 3D WebAssembly solver bit-identical to the native one. This is #56, the 3D solver interface shared
  by devices and native solvers. It is checked first on the simulated boards (`dyne_split::boards_sim`), with loss.
- **Constraints already known**, to be settled in the build, not here:
  - **Diagonal neighbours.** D3Q19 has directions along the floor plane's diagonals, so a 4 × 4 layout needs
    values from diagonal neighbours, while a board config allows at most 4 neighbours (`board::MAX_LINKS`). The
    standard remedy is a two-phase exchange: first along x, then along y, forwarding corner values. It needs no new
    neighbours.
  - **Border message size.** A border face carries 5 directions × 48 cells = 240 values (the 4 × 12 face) or
    5 × 96 = 480 values (the 8 × 12 face), more than `board::MAX_LINK_VALUES` (170). That means several messages
    per face, a larger limit, or a split whose faces are smaller.
- **Hardware run**: on a hardware day arranged by the maintainer (`hands-on`), with message loss injected by the
  firmware's test setting (`node-esp32/main/node_v2.c`, the counterpart of dyne-sim2d's `--loss`).

## 4. Pass conditions

All must hold. These follow the decision's items 1 to 4.

| # | Condition | How it is checked |
|---|---|---|
| P0 | The solver is correct: the square-duct order lies between 1.8 and 2.2 | a test in `dyne-native` (CI) |
| P1 | The total state is above 6 442 450 944 bytes | printed by the large run from the grid size, and recorded |
| P2 | The large run reaches step 2000 on a PC's CPU, with no non-finite value | the run's record: time taken, peak memory, whether it ran in memory or from disk |
| P3a | At a size that fits on one machine (64 × 48 × 32), split equals single, bit for bit, for 2, 8 and 27 regions and for three queue orders | CI (`scripts/ci-check.sh`) |
| P3b | At the large size, at least three runs that differ in split, region count and queue order give the same SHA-256 of the final state | the run's record |
| P4 | The 16-board coarse run equals the PC's single solution bit for bit, both without loss and with loss injected (10 %) | simulated boards in CI; hardware on the hardware day |
| P5 | The three-way table (section 5) is written, with wins and losses both recorded | the result record |

If time runs short, P4 goes from 16 boards to 8 (the decision's cut order). P1 to P3 are not cut.

## 5. The three-way comparison (reported, not a pass condition)

The comparison uses the coarse version, so it can be read on the hardware. The same 16 boards are placed in the room
at recorded positions (#486, step 1).

- **A: placement and physics.**
  - Each region sits on the board at its place.
  - The cuts follow the partition wall: solid cells exchange nothing, so a cut along a wall carries fewer values.
  - The time scale of each coupling (#486, step 4) decides nothing here yet, because every coupling is exchanged
    every step.
- **B: a general split.** This is `partition::multilevel` on the cell graph with 16 parts and no positions. Parts go
  to boards in id order.
- **C: all central.** One PC computes the whole grid. Each board sends one reading per step (the vent sensor or a
  thermometer, as placeholder inputs) and receives its own region's values back. All traffic goes through the access
  point.

The measures follow the measures record (`2026-12-18-structure-aware-split-measures.md`), with #486's placement
measures once they are added:
- bytes per step;
- radio hops;
- delay in steps, and in milliseconds on hardware, marked as an upper bound;
- messages sent and received per board, from the boards' logs;
- computation in gal's three columns;
- time taken.

**Hypotheses, stated before measuring.** They are reported held or refuted, like H1–H4 of the measures record:
- **G1-H1**: A sends fewer bytes per step than B.
- **G1-H2**: A's mean radio hops per message are no more than B's.
- **G1-H3**: C sends more bytes per step through the access point than A sends over all its links.
- **G1-H4**: C's delay from a reading to its use is longer than A's one-step delay between neighbours, in
  milliseconds on hardware.

## 6. Alternatives considered

- **Incompressible Navier–Stokes with a projection step.** This needs a pressure Poisson solve over the whole domain
  every step. A Poisson solve is a domain-wide component, which is exactly what #486 and #473 study with the coarse
  problem. But making a global iterative solve bit-exact across splits needs a fixed reduction order everywhere. That
  is a larger risk for the condition that is not cut (P3). It is kept as the follow-up that shows the coarse
  problem.
- **The 3D wave equation (`wave3d`) at a large size.** It already exists, but it is not airflow, and the decision
  names a room's airflow.
- **f32 to halve the state.** This would drop the run below 6 GB at this grid, or need a larger grid. The boards and
  the PC must use the same precision for P4, and f64 matches the existing solvers.

## 7. Open questions, answered on 2026-12-18 (coordinator, from the maintainer)

- **The PC**: a Windows PC with an AMD Ryzen 3 3100 (4 cores, 8 threads), 15.9 GB of memory and about 297 GB free on
  a second drive. Two copies of the state (about 14 GB) do not fit in memory beside Windows. So **the disk store
  through the work queue is the main path** on that PC, with the scratch files on the second drive; memory is an
  option where enough is free. The tool must build and run on Windows. Each region's working set should stay at a few
  hundred MB, with 8 worker threads. An in-place streaming scheme (such as the AA pattern), which would need only one
  copy, is an option only if it stays bit-exact; it is not chosen now.
- **The boards**: 16 of the ESP32-DevKitC-VE boards on hand.
- **The GPU at hand** (for the size condition and #471): a GTX 1660 SUPER with 6144 MiB.
- **The run of record** for P2 is on that PC. The run on the agent's cloud machine is a rehearsal
  (`docs/2026-12-18-g1-large-run.md`).
- **Still open**: where the shared-channel and path-loss placeholders come from; they are measured on hardware in #247.
