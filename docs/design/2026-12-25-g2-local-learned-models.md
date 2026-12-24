# G2: splitting a local learned model with several layers of neighbour exchange (2026-12-25)

- **Issue:** #528. **Goal:** G2 of #205 (pena-meta `decisions/2026-12-18-dyne-structure-and-placement-goals.md`).
- **Status:** proposed. The hypotheses are written before any measurement, as the decision requires.
- Written by an AI assistant (Claude Code).

## Question and dyne's part

G2's research question is stokes's: on small computers spread through a space, do models that exchange values only
with their physical neighbours fit better than a transformer that sees everything? stokes compares a graph neural
network, a transformer and a classical solver.

dyne's part is to split the local model and run it on CPUs, bit-exact with the single solution, with a small ESP32
version if it fits. Which model fits better is not a pass condition here, and nothing here claims that a local model
beats a transformer.

## The model

A local model on a 2D grid of cells, with K layers. Cell features h⁽⁰⁾ are the cell's inputs (for heat: its
temperature). Each layer computes

  h⁽ˡ⁺¹⁾(x, y) = f_l( h⁽ˡ⁾(x, y), h⁽ˡ⁾(x−1, y), h⁽ˡ⁾(x+1, y), h⁽ˡ⁾(x, y−1), h⁽ˡ⁾(x, y+1) )

- f_l is a small dense network with weights shared by every cell. Its inputs are concatenated in the fixed order
  centre, west, east, south, north. The order of operations follows mlp-core's forward pass, with `libm::tanh`.
- Missing neighbours at the grid's edge read a fixed value: 0, the Dirichlet border.
- The output is read from h⁽ᴷ⁾.

This is a message-passing graph network on the grid graph, with a fixed neighbour order instead of a sum over
neighbours. With K = 1 and one feature it is G7's stencil (#506). The feature width, K and the inputs are to be
matched with stokes's graph network through the coordinator; the defaults until then are width 4 and K = 1, 2, 3.

## Two ways to exchange in a split run

A region needs, for layer l, its neighbours' h⁽ˡ⁾ at the cells next to its cut.

- **Per layer (P):** before each layer, each region receives one cell-wide border of h⁽ˡ⁾ from each neighbouring
  region. That makes K exchanges per step, each of width features × border cells.
- **Wide border once (W):** before the step, each region receives a K-cell-wide border of the inputs h⁽⁰⁾. It then
  computes the layers on a shrinking area that includes the border cells. That makes one exchange per step, of
  width K × border cells × input features, plus redundant computation on the border cells.

The two schedules compute the same values in the same order for every cell they own, so both should equal the
one-machine run bit for bit. They differ in bytes, messages, delay and computation: W trades messages for
computation.

## Hypotheses (before measuring)

- **L-H1 (pass condition):** for K = 1, 2, 3 and 1×1, 2×1, 2×2, 4×4 regions, run on that many threads, the split
  output after one step and after 20 steps (output fed back as input) equals the one-machine output bit for bit,
  with schedule P and with schedule W.
- **L-H2 (pass condition):** P and W give the same bits as each other (this follows from L-H1, but it is checked on
  its own).
- **L-H3 (reported, with a direction):** per step, W sends fewer messages than P (1 against K per neighbour), and
  more values when the input width is at least the feature width. W's extra computation on the border cells grows
  with K² × the cut's length. The counts are reported, and the crossover is given in bytes and messages, using G3's
  energy per bit once #247 has measured it.
- **L-H4 (reported):** memory per device (weights, features, borders) for each schedule, against the ESP32 device
  build's limits. This decides whether the ESP32 version fits.

## Measures

The counted measures of `docs/design/2026-12-18-structure-aware-split-measures.md`:
- bytes and messages per step;
- the most neighbours;
- memory per device;
- operations per device;
- the delay in exchanges per step.

All are counted, not measured on hardware.

## Not in scope

- Training. G7 covers split training; here the weights are fixed, from a seed or from stokes.
- Accuracy against the heat equation. That is stokes's comparison.
- Graph networks on irregular graphs. Later, with #472's structure readers.

## Alternatives considered

- **A sum over neighbours (permutation-invariant message passing) instead of a fixed order.** Rejected for now: a
  sum's floating-point grouping must then be fixed per cell, which the fixed order already does. It can be added
  if stokes's network uses a sum.
- **Exchanging only once per K steps.** Out of scope: it changes the computation, the slower exchange of #510/#511.
