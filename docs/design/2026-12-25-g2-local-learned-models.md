# G2: splitting a local learned model that exchanges only with its neighbours (2026-12-25)

> **Goal labels retired (2026-12-27, #567).** The goals G1 to G7 of #205 were retired; this work now belongs to stage 6 of the dyne-split rework (#561: models that talk only to neighbours). The text below is unchanged.

- **Issue:** #528. **Goal:** G2 of #205 (pena-meta `decisions/2026-12-18-dyne-structure-and-placement-goals.md`).
- **Status:** proposed. The hypotheses are written before any measurement, as the decision requires.
- **Changed 2026-12-25, before any code:** the model is stokes's A2, relayed by the coordinator. The first draft's
  K-layer model stays only as extra cases.
- Written by an AI assistant (Claude Code).

## Question and dyne's part

G2's research question is stokes's: on small computers spread through a space, do models that exchange values only
with their physical neighbours fit better than a transformer that sees everything? stokes compares a graph neural
network, a transformer and a classical solver.

dyne's part is to split the local model and run it on CPUs, bit-exact with the single solution, with a small ESP32
version if it fits. Which model fits better is not a pass condition here, and nothing here claims that a local model
beats a transformer.

## The model: stokes's A2

From stokes main 8c8aa6e (`stokes/models.py`, `SwarmA2`; design record `docs/design/2026-12-11-first-comparison.md`,
row A2), as relayed by the coordinator on 2026-12-25:

- **One small dense network, the same weights at every grid point.** It runs on that point's 3×3 neighbourhood.
- **Heat inputs, 10 per point:** the current field's 3×3, row by row (dj = −1..1 outer, di = −1..1 inner), then the
  source density at the point. Waves have 19: the current 3×3, the previous 3×3, then the source.
- **Scaling:** each input is divided by a fixed scale_in, and the output is multiplied by scale_out. Both are fitted
  once and saved with the model.
- **Layers [10, 39, 39, 1]:** tanh after each hidden layer, a linear output, float64, y = x·W + b with W shaped
  (in, out). That is 2029 parameters, within the 2048 of mlp-core's device build.
- **Output:** the change over one reference step, new = current + out × scale_out. Dirichlet faces are then reset.
- **Edges:**
  - neighbours are fixed-position inputs (no sum or learned messages);
  - at the grid's edge, zero-gradient and absorbing faces mirror the adjacent interior value into the halo, and
    Dirichlet faces put the face value there.

dyne evaluates the network in mlp-core's operation order, with `libm::tanh`, so that every point's products run in a
fixed order. stokes notes that its numpy evaluation can differ in the last bits (up to 9e-16) with BLAS block sizes.
So **split against single is compared bit for bit inside dyne**. A comparison against stokes's numpy output uses a
tolerance of 1e-12, and is reported, not a pass condition.

## What the split needs: a halo of one point, corners included

The 3×3 neighbourhood reads the diagonal neighbours, so a region needs its neighbouring regions' corner cells too.

- **Direct (D):** each region exchanges with every region it touches, diagonals included. An inner region of a 4×4
  split then has 8 neighbours, more than the boards' 4 (`dyne_split::board::MAX_LINKS`, node-esp32).
- **Relayed (R):** two phases per step. First the x-neighbours exchange their edge columns. Then the y-neighbours
  exchange their edge rows, extended by the cells just received, so the corner values arrive through the edge
  neighbours. That makes at most 4 neighbours, two messages per pair per step, and the same values.

## Hypotheses (before measuring)

- **L-H1 (pass condition):** with the A2 form (heat, Dirichlet ends, weights from a fixed seed until stokes's
  trained weights arrive), for 1×1, 2×1, 2×2 and 4×4 regions on that many threads, the split field after 1 and 20
  steps equals the one-machine field bit for bit, with schedule D and with schedule R.
- **L-H2 (pass condition):** schedule R never needs more than 4 neighbours per region, and gives the same bits as
  D.
- **L-H3 (reported):** values and messages per step, and the most neighbours, for D and R. Expected: R sends the
  same values, in messages to at most 4 neighbours instead of 8, with one more exchange phase per step.
- **L-H4 (reported):** memory per device (2029 weights, the region's field and halo) against the ESP32 device
  build's limits. This decides whether the ESP32 version fits.
- **Extra cases (reported):** the first draft's K-layer variant (K = 2, 3) with schedule R and a K-wide halo, for
  L-H1's bit-identity only.
- **Against stokes (reported, once its trained weights and a test field come through the coordinator):** dyne's
  single run against stokes's numpy output, within 1e-12.

## Measures

The counted measures of `docs/design/2026-12-18-structure-aware-split-measures.md`:
- values and messages per step;
- the most neighbours;
- memory per device;
- operations per device.

All are counted, not measured on hardware.

## Not in scope

- Training (G7 covers split training).
- Accuracy against the heat equation, which is stokes's comparison.
- stokes's per-region variant A2v, which is not the model going to dyne.
- Waves (19 inputs), until heat holds.

## Alternatives considered

- **A message-passing network with K layers (the first draft).** Kept only as extra cases: stokes's A2 is a
  pointwise network on a fixed 3×3 stencil.
- **Diagonal exchange only (D).** Kept as the reference, because it needs 8 neighbours on the boards.

## Results (2026-12-25, fixed-seed weights; `dyne_native::a2`, example `g2_a2_split`, CI step 79)

The grid is 34 × 34 points with a Dirichlet border.

| regions | direct: values / messages / most neighbours | relayed: values / messages / most neighbours | memory per device |
|---|---|---|---|
| 1×1 | 0 / 0 / 0 | 0 / 0 / 0 | 32 616 B |
| 2×1 | 64 / 2 / 1 | 64 / 2 / 1 | 24 936 B |
| 2×2 | 132 / 12 / 3 | 132 / 8 / 2 | 20 856 B |
| 4×4 | 420 / 84 / 8 | 420 / 48 / 4 | 17 832 B |

- **L-H1 held:** split equals one machine bit for bit after 1 and 20 steps, with both schedules and every split.
  Each region ran on its own thread.
- **L-H2 held:** the relayed schedule needs at most 4 neighbours, and gives the same bits as the direct one.
- **L-H3 (reported):** relaying sends the same values in fewer messages: 48 against 84 for 4 × 4. The cost is a
  second exchange phase per step, so one more message delay.
- **L-H4 (reported):** the 2029 weights fit mlp-core's device build (2048 parameters). Each region holds at most
  1024 points, within `split-actor`'s 2048. So the ESP32 version fits in memory; running it is a hardware day.

### With stokes's trained model (2026-12-26; example `g2_a2_handoff`, CI step 81)

The handoff files come from stokes merge commit 80b5c0f (stokes#89, written at stokes 854fa91), copied unchanged into
`crates/dyne-native/tests/data/a2-heat/` by the coordinator. They hold the trained A2 heat model (`.dynm`, 2029
parameters, seed 0 of the chosen trial) with the run's fitted input and output scales, and test trajectory 0 at
step 500 on 128 × 128 points. Their SHA-256 match the manifest's.

> **Corrected handoff (#545, 2026-12-26).** The first handoff (stokes 52dd1e4, stokes#76), merged with #535, carried
> unit scales instead of the fitted ones (stokes#82). With those, one step changed the field by up to 0.97, and the
> checks were checks of the pipeline only. The files here are the corrected ones. `a2-heat.dynm`, `input.f64` and
> `source.f64` are byte-identical to the first handoff's; the scales, `output.f64` and the manifest changed. With
> them the largest change in one step is 6.107e-4, which matches stokes's figure of about 6.1e-4.

- **Against stokes: within 1e-12.** dyne's one step (mlp-core's evaluation) differs from stokes's NumPy
  `output.f64` by at most 1.1e-16, and 14 231 of 16 384 points are bit-identical. The rest differ only by the order of
  the sums in stokes's matrix products. With the first handoff's unit scales the figures were 6.4e-14 and 905.
- **Within dyne: bit for bit.** For 2×2, 4×4 and 8×8 regions, with both schedules, after 1 and 20 steps, the split
  equals the one-machine run (L-H1). The relayed schedule keeps every region within 4 neighbours (8 directly), with
  224 messages instead of 420 at 8×8 (L-H2).
- **A reading found by the check:** the manifest's zero-gradient face ("copy the adjacent interior value") means a
  mirror about the edge point: the halo takes the point one in from the edge (u₋₁ = u₁). Copying the edge point itself
  gave differences up to 7.1e-2 on the three zero-gradient edges, with the interior exact. The mirror reproduces
  stokes's output. `dyne_native::a2::Face::ZeroGrad` now mirrors.

### Extra case: K layers per exchange (2026-12-27; #553, example `g2_a2_klayers`, CI step 88)

Every K steps each region receives a K-wide halo once (relayed: along x over its own rows, then along y, K points
wider, from the region straight above or below). It then computes K steps locally on an area that shrinks by one
point per step. The ring is refreshed in each step as on one machine (`dyne_native::a2::run_split_k`). With
stokes's trained A2 on the handoff field (128 × 128, the handoff's faces):

| regions | K | exchanges per 21 steps | values | messages | most neighbours | extra points computed | bit-exact after 1, 20, 21 steps |
|---|---|---|---|---|---|---|---|
| 2×2 | 1 | 21 | 10 836 | 168 | 2 | 0 % | yes |
| 2×2 | 3 | 7 | 11 004 | 56 | 2 | 3.2 % | yes |
| 4×4 | 1 | 21 | 33 012 | 1 008 | 4 | 0 % | yes |
| 4×4 | 3 | 7 | 34 524 | 336 | 4 | 9.7 % | yes |
| 8×8 | 1 | 21 | 79 380 | 4 704 | 4 | 0 % | yes |
| 8×8 | 2 | 11 | 87 472 | 2 464 | 4 | 11.5 % | yes |
| 8×8 | 3 | 7 | 87 612 | 1 568 | 4 | 23.9 % | yes |

- **L-H1 holds for the extra case.** Every case equals the one machine bit for bit, including 21 steps, which is
  not a multiple of 2 or 3.
- **Fewer messages for more work.** K = 3 sends a third of the messages, with a few percent more values. The price
  is the overlap each region recomputes, 3 % to 24 % more points, growing as regions get smaller.
- **Not compared:** time and energy on real links. Which K pays depends on the boards' cost of a message against a
  point's compute, which the hardware day measures (#247, #548).

**Still to do:**
- waves (19 inputs);
- the ESP32 run, a hardware day.
