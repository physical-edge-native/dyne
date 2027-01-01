# A global model for structures made only of physics solvers

- Date: 2027-01-01. Issue #603. Written by an AI assistant (Claude Code). **Status: option B is built**
  (`crates/dyne-split/src/balance.rs`), for heat, flow, airflow, waves and vibration. Decided by the coordinating agent, an AI assistant, on
  2027-01-01 (#603); the maintainer can overturn it.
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
| **B. Keep the books** | per neighbour, the sum of what flowed over the border by its own reckoning | the missing half of every difference | the correction is exactly zero, see below | **chosen** |
| C. Solve coarsely | the mean of its values | the difference from a coarse solution over the whole domain | the correction is not zero: bits are lost, or it has to be switched off | It changes a result that is right |
| D. Fit to sensors | what its sensors say against its values | a shift towards the sensors | equal to one device only if that one device does the same | Useful, and another task: it needs sensors, and a reference of its own. Can be added to B later |

A is contained in B: the same summaries can carry the sum, smallest and largest value for the screen and for a warning.

## What it does

Each part keeps one number per neighbour: the sum, since the start, of what flowed over their border as the part itself reckoned it. Every
`N` steps (50 unless `--set balance_every` says another number) it sends these numbers up, and with them the total, the least and the
largest of its values, which the global model reports as the state of the whole (option A). For every two neighbours the global model subtracts
the two sums **of the same step**. What does not agree was created or lost at that border; half of it is owed to each side. A part is sent all it
was ever owed and adds what is new of it to its cells, in equal shares.

**Why the synchronous mode keeps its bits.** With every message in time both sides reckon with the same numbers in the same order. So the two
sums have the same bits and their difference is exactly zero, not merely small. Zero is not added (adding it can turn -0 into +0). There is no threshold
to choose. In this mode the global model is a check as well: a difference means that a message was damaged or a part is wrong,
and the run stops and says so.

**When a message is lost and never arrives.**

- *Between two parts:* the receiver goes on with an older value, so the two sums differ, and the difference is given back. The total is right
  again, up to what went wrong since the last summary; where the amount is missing is not known. If a border is cut for good, the values near it stay wrong.
- *To or from the global model:* all messages hold sums since the start, so the next one makes the lost one good, and nothing is given back twice.
  The global model compares two neighbours once it has both their sums of one step. Tested with half of these messages lost.

**When the global model's device is lost.** The parts go on without corrections, and totals drift as they would without it. The global model
keeps nothing that the next summaries do not bring again: when its device is back, or another one takes over, it corrects what was missed in between.
Tested with a gap of 1,000 steps. `dyne run --runtime`, which loses devices during a run, does not carry this global model yet and refuses such a plan.

## Which sums, and for which equations

| Equation | What is balanced | Is the sum of the values conserved? |
|---|---|---|
| heat | the heat that flows over the border | yes, with insulated or periodic outer edges |
| `advection_upwind` (a constant flow) | the amount carried over the border | yes, with periodic edges; otherwise it flows in and out |
| `lbm` (airflow) | the mass that passes the border, in both directions | yes |
| `wave`, `vibration` | the force over the border, as the change of the momentum | **no**: the sum of the values moves on its own. What is conserved is their change per step |

With a fixed outer edge heat leaves there; what two neighbours exchange must still agree, and that is what is balanced. For an equation that conserves no sum it still
gives back what two neighbours disagree about: for waves that repairs the momentum, and not the shape of the waves.

**It does not make the real-time mode stable.** Waves and vibration with late messages gain energy at the borders until they blow up, with this
global model and without. `dyne partition` warns of it. What would prevent it is another question.

Not offered: `poisson` (it has a global component of its own), `anisotropic_diffusion`, `fourth_order` and `one_way_pair` (not worked out), places with time steps of their own,
a flow that changes during the run, and parts in fixed point. Microcontrollers do not send the sums yet: the run is a simulation on a computer.

## Measured

Simulated on one computer: 16 x 12 cells, 4 parts, 64-bit numbers. **Every error is against the run on one device in the synchronous mode, not
against the true solution of the equation.** The relative L2 difference of the last state; messages to and from the global model are as late, or as often lost, as the
others. Printed by `cargo test --release -p dyne-split --test flux_balance -- --nocapture`.

| Equation | Trouble | Steps | Without | With, N = 1 | With, N = 50 |
|---|---|---:|---:|---:|---:|
| heat, share 1/20 | one step late | 300 | 1.5e-3 | 4.5e-4 | 4.6e-4 |
| | | 3000 | 1.4e-3 | 2.0e-6 | 5.6e-7 |
| | a tenth lost | 3000 | 1.2e-4 | 2.2e-7 | 1.3e-7 |
| heat, share 1/4 | one step late | 300 | 6.5e-3 | 7.7e-5 | 4.5e-4 |
| | | 3000 | 6.4e-3 | 6.7e-15 | 1.4e-14 |
| flow, periodic | one step late | 300 | 3.5e-2 | 2.3e-2 | **4.2e-2** |
| | | 3000 | 1.4e-2 | 2.0e-14 | 8.7e-15 |
| | a tenth lost | 3000 | 2.5e-2 | 5.3e-14 | 3.5e-13 |
| airflow | one step late | 300 | 1.0e-4 | 9.7e-5 | **1.1e-4** |
| | | 3000 | 3.2e-6 | 2.6e-7 | 2.6e-7 |
| | a tenth lost | 300 | 7.4e-6 | 7.2e-6 | **7.9e-6** |
| | | 3000 | 1.7e-6 | 3.3e-12 | 3.3e-12 |
| **wave** | one step late | 300 | 0.19 | **0.20** | 0.19 |
| | | 3000 | 2.0e23 | **2.2e23** | 2.0e23 |
| | a tenth lost | 3000 | 0.34 | 0.25 | 0.26 |
| **vibration** | one step late | 3000 | 9.1e83 | 7.2e83 | 9.1e83 |
| | a tenth lost | 3000 | 6.5e8 | 4.1e8 | 4.4e8 |

"Share" is the part of a difference between two cells that flows in one step.

- After 3,000 steps the error of heat, flow and airflow falls to a tenth or less, which was the condition set before building. After a long run almost all
  of the error was the wrong total.
- **In short runs it gains little and can be slightly worse** (bold): the error is not yet a wrong total, and what is given back is spread over the whole part, not put where it is missing.
- Waves and vibration gain little or nothing.

## What it costs

For a part with `k` neighbours `k + 3` numbers up and one down, 8 bytes each, every `N` steps. The plan counts them as `summary`. In the test's heat problem (192
cells, 3 parts, N = 50) that is 576 bytes per second next to 76,800 between the parts. **A model of this kind always sends more than the exact
split of the same problem**, which needs no global model and gives the same result in the synchronous mode. What it is for is the real-time mode.

## How to ask for it

```sh
dyne partition heat.toml --devices map.yaml --ai-mode structure-native --convert-mode solvers -o out/
```

Splitting a problem as before stays as it is: `exact_partition`, no global model, the same bytes. `--ai-mode structure-native` alone still turns a heat problem into
small linear models. `global_model` in the device map names the device, and `parts: false` keeps it free of a part.

## The same form for a program of your own

Balancing is one use of a simple form: **every part sends a few numbers, and every part gets a few back**. In the plan it is a `Gathering`: how many numbers up (so many, and so many more per neighbour), how many
down, their bytes, and every how many steps.

A program that is not Dyne's can use the form too. Its first user is a room in which every microcontroller predicts its own places with constant velocity: each board sends three numbers of what
it sees of a moving body, and the one global model adds them up and returns the body's position to all boards. Dyne does not compute either; it divides the places, places the
global model, counts the traffic and checks the plan. The coupling graph (`.dcg`) gets one line:

```text
"reduction":[{"up":3,"down":2,"bytes":4,"every":1}]
```

"Reduction" is the usual word for combining numbers of all parts into a few. `plan.json` then has a global model of the kind `reduction`, and the plan is `structure_native` if its
parts also exchange with direct neighbours only. A graph given directly keeps all its couplings: where two parts that touch have no direct link, the plan is `distributed`, and the remedy is another device map
or division. `dyne run` of such a plan in the real-time mode shows the messages and their times, without arithmetic.
