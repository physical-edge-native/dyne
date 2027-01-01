# A global model for structures made only of physics solvers

- Date: 2027-01-01. Issue #603. Written by an AI assistant (Claude Code). **Status: proposal; nothing is built.**
- Given: every Structure-Native Model has exactly one global model (pena-meta, `decisions/2027-01-01-structure-native-model.md`).
  It gets summaries from the small models and sends corrections back.

## The question

Heat, waves and flows reach only their neighbours in a step. In the synchronous mode the split solvers give the bits of one device,
so a global model has nothing to add there, and must change nothing. What is it for, and how does the synchronous mode keep its
equality?

## What goes wrong without it

In the real-time mode nobody waits. Two neighbours then work out the flow over their common border from values of
different steps, and one gives away another amount than the other gets. No neighbour can see this. Measured with dyne's
real-time run of a heat problem (16 x 12 grid, 4 devices, every message one step late, compared with the synchronous run):

| Steps | Error | Error without the change of the mean |
|---:|---:|---:|
| 300 | 3.0 % | 1.0 % |
| 3000 | 3.0 % | 0.003 % |

After a long time the whole error is **one number**: the total amount of heat is wrong, and nothing ever brings it back. That is
knowledge about the whole, which is what a global model is for.

## Options

| | Summary of a part | Correction | Synchronous mode | Judgement |
|---|---|---|---|---|
| A. Watch | sum, smallest, largest value | always zero | unchanged | It makes the plan fit the definition and corrects nothing. A name without a function |
| **B. Keep the books** | per neighbour, the sum of what flowed over the border by its own reckoning | the missing half of every difference | the correction is exactly zero, see below | **recommended** |
| C. Solve coarsely | the mean of its values | the difference from a coarse solution over the whole domain | the correction is not zero: bits are lost, or it has to be switched off | It changes a result that is right |
| D. Fit to sensors | what its sensors say against its values | a shift towards the sensors | equal to one device only if that one device does the same | Useful, and another task: it needs sensors, and a reference of its own. Can be added to B later |

A is contained in B: the same summaries can carry the sum, smallest and largest value for the screen and for a warning.

## B in detail

Each part keeps one number per neighbour: the sum of the flows over their border, as it used them. Every `N` steps it sends these
numbers up. The global model subtracts, for every pair of neighbours, one side's number from the other's. The difference is what was
created or lost at that border. Half of it goes back to each side, spread over the part's cells. It remembers
what it has given back, so nothing is corrected twice.

**Why the synchronous mode keeps its bits.** With every message in time both sides use the same flow: the same bits, added in the same
order. So the two sums are the same bits and their difference is exactly zero, not merely small. A correction of zero is not added at all
(adding zero can turn -0 into +0). There is no threshold to choose, and no assumption about rounding. In the synchronous mode
the global model becomes a check as well: a difference that is not zero means that a message was damaged or a part is wrong.

**What it costs.** One number per neighbour up, one per part down. With 4 neighbours and N = 50 that is 40 bytes per part every 50 steps.

### A prototype

A separate program in Python, outside the repository, explicit solvers on a 16 x 12 grid, 4 parts, 400 steps. Summaries and corrections are as late as the other messages. Error
against the synchronous run, last tenth of the steps:

| Solver | Trouble | Without | With B, N = 1 | With B, N = 50 |
|---|---|---:|---:|---:|
| heat, share 0.05 | 1 step late | 0.14 % | 0.038 % | 0.037 % |
| heat, share 0.25 | 1 step late | 0.62 % | 0.0067 % | 0.0052 % |
| heat, share 0.25 | 10 % lost | 0.069 % | 0.0005 % | not run |
| heat, share 0.25, 16 parts | 1 step late | 0.49 % | 0.0006 % | not run |
| flow in one direction | 1 step late | 2.8 % | under 1e-10 | under 1e-6 |
| **waves** | 10 % lost | 17 % | 9 % | not run |
| **waves** | 1 step late | grows without bound | **grows without bound** | not run |

With every message in time the correction was exactly zero and all bits were equal, for all of them.

**What B does not do.** It repairs totals, not shapes, and not stability. Waves with late messages gain energy at the borders until they blow up, with and
without it. The global model could see that (the energy is a sum as well) and report it. Stopping it is another question, and
belongs to the stability of the real-time mode. In the first steps the gain is small, because the error is not yet a wrong total.

## Where it applies

| Solver | Book | |
|---|---|---|
| heat (also with coefficients per place), flow (`advection_upwind`), `anisotropic_diffusion` | the flow over the border | as above |
| wave, vibration | the force over the border (the total is the momentum) | totals only, no stability |
| `lbm` and its variants | the mass over the border | to be measured |
| poisson | has its global component already | unchanged |
| `fourth_order`, `one_way_pair` | to be worked out | later |

With a fixed border of the whole domain the total is not constant, but what two neighbours exchange must still agree, so B works there too.

## How the user asks for it

Splitting a problem as today stays as it is: kind `exact_partition`, no global model, the same bytes. A Structure-Native Model made of solvers is asked for, for example
`dyne partition heat.toml --devices map.yaml --ai-mode structure-native --convert-mode solvers`. Today `--ai-mode structure-native` turns a
heat problem into small linear models; that stays the default of this option.

## To be decided

1. Which option (recommended: **B**, with the watching of A in the same summaries).
2. Whether it is asked for (recommended) or becomes the default for every split problem. A default would change every existing plan.

## Pass conditions, before building

- Synchronous mode: the bits of one device, for every solver in the table that gets it, and the correction is exactly zero in every step.
- Real-time mode, heat and flow: after 3000 steps with every message one step late, the error is at most a tenth of that without the global model. If not, it is reported as failed.
- Waves: reported as measured; no improvement is promised.
