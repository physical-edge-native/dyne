# Converted models in the real-time mode

- Date: 2027-01-01. Issue #590. Written by an AI assistant (Claude Code).
- Asked for by the maintainer: a converted model has to run where nobody can wait for late messages, and the accuracy
  lost under delay has to be measured.
- The measures and pass conditions below were written before any measurement.

## Where we are

`dyne partition --ai-mode structure-native` gives small models that exchange values with their neighbours, and one
global model that gets their summaries and returns corrections. There are five kinds of conversion, with four engines:

| Conversion | Example | Engine | Real-time mode |
|---|---|---|---|
| trained small models | a heat solver, any network with places | `sn::run` | no |
| weights kept, messages along edges | GraphCast | `sn::rows` | no |
| weights kept, attention | Depth Anything 3 | the graph of operators (`oprun`) | no |
| weights kept, by roles | a vision-language-action model | `sn::roles` | no |
| parts of a body | a whole-body controller | `sn::limb_run` | yes (#561) |

## Decision

**One mailbox for all engines, at the receiving end.** In every use of a model, a device gets the same messages in the
same order. So a message is known by its sender, its receiver and its number in the use. The engines stay as they are:
where a device takes a message from the network, it puts it into its mailbox and gets back the newest message with that
number that has arrived by now. With every message in time that is the message itself, so the run is the synchronous run.

- **One use of the model is one step.** A step lasts `1 / --rate-hz`.
- **When a message arrives** is the rule the controller already has: it leaves after its sender's computation and takes the
  way's latency, together `L` steps. If `L` is a step or more, it can be used `floor(L)` steps later. Below that, the `k`-th
  exchange of a use is in time if the computation and `k` latencies fit into the step, and one step late otherwise.
- **Lost messages** are drawn from a seed, the message and the step. A lost message is not sent again; the next step sends a
  newer one.
- **The first use is a synchronous one.** Everybody waits once, so that every mailbox has one of each message. Otherwise
  zeros would stand in for values that are far from zero (a temperature, a latent vector). The controller starts with zeros
  and stays as it is: its training centres its values around zero.
- **Late values replace the same message of an earlier use**, of the same round. They are not extrapolated.
- The global model answers in every step from the newest summaries.

**What the plan says.** `mode: realtime`, and no equality with one device. A model that reads its own output needs
`--allow-unverified`, unless something is shown for late values too (since #669; `docs/research/2027-01-01-late-values-stability.md`): a shown
bound for the synchronous run says nothing about a run with late values. A model used once
per input needs no such permission, because no error goes round again; the plan notes that late values change the result.

## Other ways that were not taken

- *Send again and wait a little*: that is the synchronous mode with a limit; it needs a clock that all devices share.
- *Extrapolate from the last two values*: it doubles the memory of a mailbox and makes noise larger. It can be added
  behind the same mailbox if the measurements ask for it.
- *An engine of its own for the real-time mode*, as the controller has: four more copies of the arithmetic.

## What is measured

The **error** of a step is the relative L2 distance between the outputs of the real-time run and those of the synchronous
run of the same converted model on the same inputs: `|y_rt - y_sync| / |y_sync|`. Reported are the mean and the largest
over the steps after the first. The distance between the converted and the original model is another number, and is given beside
it where it is known.

Varied: all messages 0, 1, 2 or 4 steps late; 0, 1, 10 or 30 % of the messages lost, with three seeds. The inputs change from
step to step; a constant input would hide everything.

As a comparison: **the whole answer, `d` steps old**, that is `|y_sync(s - d) - y_sync(s)| / |y_sync(s)|`. It is what one
device would give that computes everything and whose inputs and answers need `d` steps on their way.

| | Statement | Passes if |
|---|---|---|
| R1 | Every message in time: the synchronous run | all outputs have the same bits, for every kind of conversion |
| R2 | The same seed gives the same run | all outputs have the same bits twice |
| R3 | A model used once per input recovers | after the last late or lost message, the next use in which everything is in time has the synchronous run's bits |
| R4 | Late neighbours cost less than a late answer | for a model used once per input, the mean error with messages `d` steps late is below that of the whole answer `d` steps old |
| R5 | A model that reads its own output does not run away | all values stay finite over the run, and the error of the last tenth of the steps is at most twice that of the tenth before |

R1 to R3 are about correctness and have to pass. R4 and R5 are hypotheses about accuracy: they can fail, and then the record says so with the
numbers. R5 is an observation over a finite run, never a proof of stability.

## Limits

- Delays and losses are simulated in one process. No radio is involved.
- Devices that are lost while such a model runs are not covered here.

## Results (2027-01-01)

Simulated in one process, on one computer. Heat on a 16 x 12 grid, 300 steps when the model goes on from its own output, 64 steps with
moving inputs when it is used once per input. "Share" is `alpha dt / dx^2`: how much of each neighbour goes into a new
value; 1/4 is the solver's stability limit in 2D, where only the neighbours count. Made with
`cargo run --release -p dyne-split --example realtime_accuracy -- DIR [STEPS] [--once]`; the trained models with
`--max-steps 2000 --data-gen seed=3,count=64`.

| | Result |
|---|---|
| R1 in time = synchronous | **passes** for trained small models, kept weights with messages along edges, and conversion by roles (tests) |
| R2 same seed, same run | **passes** for the three (tests) |
| R3 recovers after a loss | **passes** for kept weights and by roles (tests) |
| R4 late neighbours cost less than a late answer | **holds** in the three cases below, with a margin that shrinks when more places are on a border |
| R5 does not run away | **holds** in the seven cases run (own coefficients with share 0.05, 0.2 and 0.25; trained with 0.05 and 0.2 on 4 devices, with 0.25 on 4 and 16): the largest factor between the last two tenths was 1.96, the limit 2 |

Used once per input, trained models, mean error:

| Share, devices | Messages 1 step late | The whole answer 1 step old | 4 steps late | 4 steps old |
|---|---:|---:|---:|---:|
| 0.05, 4 | 0.75 % | 20 % | 2.6 % | 69 % |
| 0.25, 4 | 7.0 % | 22 % | 24 % | 76 % |
| 0.25, 16 (12 places each) | 12 % | 22 % | 41 % | 74 % |

Going on from its own output, the problem's own coefficients, 4 devices, mean error:

| Share | 10 % lost, none late | 1 step late | 2 steps late | 4 steps late |
|---|---:|---:|---:|---:|
| 0.05 | 0.33 % | 3.0 % | 5.8 % | 11 % |
| 0.2 | 1.1 % | 12 % | 22 % | 39 % |
| 0.25 | 1.4 % | 14 % | 26 % | 46 % |

- **Delay costs much more than loss.** One step of delay costs about ten times as much as 10 % lost messages.
- **The error does not go away.** With the problem's own coefficients the last tenth of the steps has the same error as the tenth
  before (factor 0.99 to 1.00): late values change the total amount of heat, and nothing brings it back. Measured with share 0.05
  and every message one step late: after 3000 steps the error is 3.0 %, and 0.003 % once the change of the mean is taken out.
- **A poor model hides this.** The trained model with share 0.25 on 4 devices is close to the solver for one step (0.943) and far from it after
  300 synchronous steps (L2 norm 10.6, the solver's 1.44). Its error with late messages went up and down without a pattern
  (1 step late: 25 %, and 5.7 % when 10 % were lost as well). The distance to the synchronous run says something only where the
  synchronous run itself is good.

What is missing: models with attention, and trained models of real size. Kept weights and roles were checked with small made-up
weights, for which an accuracy means nothing.
