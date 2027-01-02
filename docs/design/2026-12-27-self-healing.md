# Self-healing and operation in dyne-split (2026-12-27)

Written by an AI assistant (Claude Code) for issue #561. It records how the crate `dyne-split` prepares for and
handles the loss of a device, and the choices that the maintainer's instructions left to the implementation.
Choices marked *provisional* wait for the maintainer.

## What was built

| Part | File | In one sentence |
|---|---|---|
| Clock | `src/clock.rs` | Everything that depends on time reads it through the trait `Clock`; tests move a `MockClock` by hand |
| Fallback plans | `src/heal.rs` | At the split, the ordinary split is made again without each device in turn; the results are written beside the plan |
| Resource keeper | `src/keeper.rs` | Holds `resource.yaml` as observed: heartbeats, silence, moves, lost messages, and the polling of `device.yaml` |
| Self-healing run | `src/heal_run.rs` | Simulates the devices of a plan in one process, switches plans at one step number, restores lost state |
| Record and replay | `src/record.rs` | Keeps what every device received per step and the hashes of the states; computes the run again on one computer |
| Flow watcher | `src/flow_turn.rs` | Says when the mean direction of a flow has stayed turned and the split is to be made again |
| Commands | `src/heal_cmd.rs` | What `dyne partition/verify/run/replay/replace` do with the self-healing options |

## Decisions

1. **A fallback plan is the ordinary split, not a patch of the running plan.** The device map is kept as the
   user wrote it; the lost device is marked `alive: false` in the resource, and the same matcher runs. So a
   fallback plan satisfies every hard rule by construction, and it equals, in parts and interfaces, the split of
   a device map that never had the device (tested). *Alternative:* move the lost part to a neighbour. Rejected:
   it needs its own proof that the hard rules still hold.
2. **The same path makes plans while running.** `DeviceMapInput` can carry the observed resource; the keeper
   hands it to the ordinary split. After a switch to a fallback plan the plan is made again and compared: equal
   parts and interfaces are recorded as `changed: false` and nothing is switched.
3. **When the remaining devices fall into groups**, the group with the largest total `flops` goes on (for equal
   totals, the one that holds the smallest id). The devices outside stay alive in `resource.yaml` and are named
   in the plan's `decisions`.
4. **Where states are saved.** A part's state goes to the devices its device reaches directly, ordered by the
   time the state takes to get there and then by id. With `rollback`, a device's own last save and the saves it
   holds for others are counted against its share of memory. *Provisional:* this is checked after the matcher
   has chosen; the matcher does not weigh it.
5. **One switch step for all devices.** `rollback`: the last step for which every state was saved. `reconstruct`
   in the synchronous mode (`exact`): the step nobody has finished. Realtime mode: the step of the notice plus a margin. `none`:
   step 0.
6. **Made-up state** is Laplace's equation between the values the neighbours hold, solved by Gauss-Seidel sweeps
   in the order of the units, then shifted to the last sum the part reported. On a chain this is the straight
   line (tested). It is reported (`reconstructed`, `W_DEGRADED`) and the plan says
   `guarantees.recovery = approximate`.
7. **A record is at the level of the exchange table**: the values of the units that crossed from one part to
   another, not the bytes of a wire format. The replay computes each part's step from that part's own values and
   the values it received, so a part that computed wrongly in the field is the first whose hash differs.
8. **Ten lost messages in a row halve a network's observed strength.** *Provisional:* the instructions say the
   strength is lowered, not by how much.
9. **A new device enters through `device.yaml` or by its own declaration** (2026-12-28). The keeper reads
   `device.yaml` at once when an unknown device is heard. If the file does not list it, a heartbeat that says what
   the device is, in the words of `device.yaml`, and which networks it is on, lets it join; one that does not is
   counted and changes nothing. The user's file is never written, and what it says of a device goes before what
   the device says of itself; from the first `device.yaml` that lists the device on, only the file decides about it.
   Such a device must not take a plan away from the others: where none is possible with it (now, or for the next
   loss), the plan is made without it, and that is reported. *Not taken:* guessing a class for a device that says
   nothing.
10. **Fallback plans are made at every split for up to 100 devices** (decided 2026-12-29; before, only with a
    self-healing option). Without such an option nothing is saved, and a device whose loss leaves no plan is the
    warning `W_NO_FALLBACK`; with one it is `E_NO_FALLBACK`. The directory gets a `healing.yaml` with
    `recovery: none`, so that `dyne run` and `dyne verify` need no second way. Above 100 devices, or with
    `--fallback-plans never`, none are made, and the plan says so; that is no warning, since nobody
    examined whether a loss could be survived. The price is one more split per device. The default is decided in the
    library's split (`commands::partition`, settings `heal` and `fallback_plans`); the command passes its options on and
    writes the same bytes. Every fallback plan is written as soon as it is made, the tables of
    the first split are given back before, and a model read from a file is split for one loss after the other,
    so they take no more memory than the split (measured by counting what is allocated: within 1 % for 3 devices; the plan
    itself is held, 2 MB for 50 devices). For a problem file or a graph several are made side by side where they need no more
    than 256 MB together, which halves the time; the amount is a constant, not what the machine has free.

11. **Losing the global component's device is degraded operation** (*provisional*). If no other device can hold it,
    the fallback plan has no global component, lists its units as suspended (reason `global`) and says so in a
    `W_DEGRADED` decision; the plan's `kind` stays, because it is about the structure. Only an ordinary unit
    without a place makes the device a single point of failure.
12. **Values that were made up are part of the record.** They cannot be computed again, so without them a replay
    across a reconstruction would differ. In the realtime mode the record also keeps when each message arrived.

## Limits

- The self-healing run computes heat problems and coupling graphs given without a model (each unit counts its
  own steps). Wave, vibration and the lattice Boltzmann method need a built-in run that continues from a given
  state and step.
- The run is a simulation in one process. Nothing here was measured on boards; real delays, real radio loss and
  the cost of sending a save are outside it.
- Suspended units cover units pinned to a device, units that need a sensor (with their constraint groups and raw-data
  couplings) and, in the realtime mode, units that no device finishes within the deadline (`deadline`) or that only a
  cloud device finishes to which the way is too slow (`cloud`). Only for a coupling graph given directly.
- The loss of the global component's actor alone is run for an iterated solve (`dyne run --runtime` on a poisson
  problem); the step-by-step run (`HealRun`) only tracks it (`W_DEGRADED` from the notice to the switch).
- In the realtime mode the built-in solvers (heat, wave, vibration, lattice Boltzmann) use the last value that has
  arrived, with the latency of each way; a carried quantity (`advection_upwind`) and the stand-in update of a graph
  still take every message as in time.
- A problem with a voxel file runs under self-healing with heat, wave, vibration and the lattice Boltzmann method. The
  record holds the cells of the file, so that a replay needs no other file. The transport by a flow and `poisson` refuse
  solid cells.
- One loss at a time is prepared for. After a second loss a plan is made at that moment, which only a coupling graph
  given directly can do with units left waiting; otherwise the run stops with `E_NO_FALLBACK`.

## Everything placed in the cloud (2026-12-28)

The rule for the global component (go on without it, report `W_DEGRADED`) holds for every unit placed in the cloud.
When a cloud device is lost and nothing on site can take what ran there in time, those units wait (`suspended`,
reason `deadline`) and the rest goes on. This is a loss, not a first split, so `--allow-suspended` is not needed, and
the cloud device is no single point of failure. If the units would fit on site one by one but not together, as few as
possible wait, the heaviest first.

A cloud device that is up but cannot be reached (the only way to it has the strength 0, or the gateway to it is lost)
counts as lost for the plan. A group of cloud devices alone is never the group that goes on, whatever its speed.

This needs a graph given directly. The plans of other inputs cannot leave units out yet.

## Many devices (2026-12-28)

A fallback plan is made for every device, so the work grows with their number. A device that holds nothing in the
plan, is on one network at most and shares it with no cloud device needs no new split: its fallback plan is the plan
itself, with a decision that says so. Every other fallback plan is a full split, with all reasons (`explain`), since
it is an ordinary plan.

All changes seen in one round (a robot that leaves takes many devices with it) lead to one new plan. Several losses
at once, or a loss while the switch for an earlier one is announced, have no prepared plan; one is made then, and
every lost part is restored at the one switch.

## A solve by iteration (2026-12-28)

A Poisson problem runs under the same self-healing run as the other problems; a step is one iteration there. What
differs: it goes on while a device is missing, since an iteration reaches the same solution from any values. The
missing units keep their last values, and there is no correction, because the coarse problem needs a sum from every
part. The solve does not count as finished in that stretch. The fallback plan has other parts, so another coarse
problem: after a loss the solution agrees within the tolerance, not bit for bit. Without a loss the bits and the
number of iterations are those of the ordinary run.

`--record` is refused: a record does not say in which iterations the correction was missing, so a replay could not
follow it.

## Training (2026-12-28)

A run of training steps is a run under self-healing like any other: a step is one training step, and what is saved is
the parameters and the optimizer's numbers. The bit-exact step does not depend on the split, so going back to a save
and running on with another plan ends at the bits of an undisturbed run; tests check that for the three optimizers.
Under the guarantee `deterministic` the sums depend on the split, so equality is not asked for; every step is also
taken on one device, and the difference after the last step and the largest of all steps are reported. `reconstruct` is
refused: parameters cannot be made up from the values at a part's interfaces.

The memory for saves is an upper bound: of everything a unit holds, the share `(1 + s) / (2 + s)` is counted (`s`
numbers of optimizer state per weight), since the gradient is not state.

## Inference (2026-12-28)

For a network or an ONNX model a step is one inference of an input of its own. An inference needs nothing of the
ones before it, so nothing is saved, and after a loss the unfinished inference is computed under the fallback plan.
Every answer has the bits of one device. A directory with a model that has no such run (a joint tree, a converted
model) is refused; before, it could be taken for a graph given directly, whose units only count their steps.

## A copy of the global component (2026-12-28)

With `--global-replica` a second device gets every part's summary as well. It is the device that carries the component
in the fallback plan for the loss of the component's device, so the switch that follows moves nothing. Both compute
the same correction from the same sums; only the first sends it, and after its loss the copy's is used from the next
step on, without `W_DEGRADED`. If the lost device held a part too, that part's summary is missing, and the run goes on
without the correction until the switch, as without a copy. The summaries are sent twice, and the plan counts that.
While running, too few devices for a copy is no error: the run goes on without one.
*Not taken:* a device chosen anew by the shortest way, which could differ from the one the fallback plan uses.

## What the saves take, in the plan (2026-12-28)

REQ-SP-5 counts what is kept for recovery as a part's memory. With `rollback`, `parts[].memory_bytes` therefore
includes the saves the part's device holds (its own last one and the copies for others), and
`parts[].saved_states_bytes` says how much of it that is. `checkpoint` states the interval, the bytes sent for one save
and what every device holds, because a device can hold saves and no part. The bytes sent are in none of the four
classes of `traffic`, whose figures stay as they were. A plan without saves has none of these keys. The statistics
list the bytes sent for every save (`checkpoint_bytes`).

## Converted models (2026-12-28, provisional)

A part of a converted model has trained weights of its own. A split from the start for the remaining devices would give
other small models and need training, which a running system cannot do. **This departs from REQ-HEAL-5** (a new plan
equals a split from the start): the part moves with its weights unchanged to a device without a part that has the
memory, the part's number format and a way to the neighbours (`heal::moves_of_parts`). If there is none it waits, its
neighbours use its last values, and `W_DEGRADED` is reported. *Not taken:* two parts on one device (a plan has one part
per device), and one conversion per device that can be lost (the training time times the number of devices, and other
answers after a loss). 
`dyne run --runtime` on a converted directory does this (`heal_live`). It does not go through the split at all: the
keeper sees the changes, `moves_of_parts` chooses the devices, and `sn::live` decides the neighbours again. Every plan
it puts in place says in its decisions that it is not the plan of a split from the start. A model with an input per
step only computes the unfinished step again. A model that reads its own outputs goes back to its last save if it was
converted with `--recovery rollback`. What is saved is every part's own values, not its weights, and the plan counts
the saves as for any other split. Without a save, or when no device is left that holds a part of it, the run starts
again from the first values, which every device has; it does not stop, unlike other runs, since nothing is lost but
time. A part that waits keeps the values the run went back to. A model that keeps nothing between two uses has nothing
to save, and the options are refused. After `dyne replace` a model may no longer be shown to bear being used again and
again; then its saves are dropped, and that is said. Comparison
is with the same model, with the same neighbours, on one device, in every step. Not possible: `--record`, faults, lost
messages by rate. Models converted with their weights kept are treated differently since 2027-01-01 (last section).

## What a run can go back to (corrected 2026-12-28)

Whether a rollback is possible was read from the running plan. A plan made between a save and a loss names other
devices for the saves, so a run could go back to a save that no device left held, and call the result right (the
simulator has every value). The holders are now kept with the save, and a lost device is struck off them. When a part
of the last save is held by no device that is left, the run stops with `E_NO_FALLBACK`.

## No copy of `resource.yaml` per fallback plan (2026-12-28)

Every fallback plan came with the `resource.yaml` it was made for. That file lists the ways between all pairs of
devices, so the copies grew with the cube of the number of devices. The text follows from `device.yaml` and the name
of the lost device, and the plan has its hash, so `dyne verify --plan` works it out again (from `device.yaml`, since a
run rewrites `resource.yaml`). In memory a fallback plan no longer keeps the text or the matcher's table of ways.
Heat on 100 x 100 places, 200 devices, one release build each: 849 MB of files and 3164 MB of memory before, 354 MB
and 1398 MB after. What remains are the plans (301 MB) and the parts' descriptions; they grow with the square.

## Going on without a takeover (2027-01-01, issue #621)

**Decision (the maintainer's):** whether a lost device's parts are taken over is a setting, since with many
microcontrollers in a room the others should be able to go on with no more work, memory or traffic than before. It is
`on_loss: take_over` (the default, as above) or `go_on`, given at the split (`--on-loss go_on`, which then makes no
fallback plans and saves nothing) or in `runtime.yaml`, which counts for that run.

What `go_on` does was left to the implementation:

- **The plan does not change**, neither at the loss nor at the return. The lost device's parts are not computed; their
  neighbours use the last values they got, which are those of the step before it stopped. Nothing is sent to it any more.
- **The synchronous mode** waits for the device until its heartbeats have been missing long enough, like with a
  takeover, and then goes on without it. From then on the result is no longer that of one device, and
  `--verify-single` says so. *Alternative:* not to wait at all. Rejected: one late heartbeat would change the result.
- **The device of the global component or global model** is treated in the same way: no corrections until it is back.
- **A solve by iteration** ends when the residual of the places that are computed is small, next to the last values of
  the others, and the report says that.
- **Heat, waves and airflow** see the missing part as places held at a fixed value. In the realtime mode a wave's fluxes are
  worked out by one side for both; where that side is missing, the other works them out from the last value. A flux that
  stays the same for ever would push the wave without end.
- **A device that is back** computes its own parts again. Its state is made up as above (6), from the values its
  neighbours still hold, but without the shift to the last sum, which would need the sums to be sent. Where nobody holds
  a value it starts from the first ones. What happened is in the statistics (`reconstructed`, `degraded` with the reason `not_taken_over`).
- **Not possible** for an inference of a divided model and for training: every result needs every part. Refused with
  `E_MODE_UNSUPPORTED`. A converted model and a converted controller can go on.
- While a device is missing, another reason for a new plan (a changed device map, a turned flow) waits, and that is reported:
  a new plan would be a takeover.

It was tried with 1,200 drawn runs of five equations in both modes, with devices stopping and coming back at random
times: all ended, none grew, and every record replayed bit for bit. 384 runs without the setting were the same byte for byte
as before. All of it is simulated on one computer; how the firmware for boards behaves is not part of this.

## A model converted with its weights kept (2027-01-01, issue #629)

The small models of such a conversion have the weights of the original, and every device has the original's files. So,
unlike the converted models above, nothing has to be trained for another division, and REQ-HEAL-5 holds: after a loss
the plan is the conversion from the start for the devices that are left, and when the devices are as they were it is
the plan of the directory again. `dyne run out/ --runtime …` uses the model `--steps` times, each time with an input
drawn from `--input-seed`; the use that was not finished is computed again (`heal_rows`).

- **The plan for a loss is made at the loss**, not beforehand for every device, since dividing a large mesh takes longer than using
  the model. The run stands still meanwhile; in simulated time this is not counted. *Alternative:* plans beforehand as for
  other models. Left out for now: one search and one pass over all edges per device.
- **The answers agree with the original's within the conversion's tolerance** (1e-4), not bit for bit: the order in which the
  edges into a vertex are added up depends on the division. `--verify-single` compares every answer.
- **The global model is needed for every answer.** If its device is lost, another one of the map's `global_model` list
  takes it, or any device if the map names none. If the map allows no other, the run waits for the device, and does not go
  on without corrections as a simulation does. If the lost device had a small model too, or if the loss cuts the others off
  from the only device named, the run ends with `E_NO_FALLBACK`, as for other computations.
- **Refused by name:** the realtime mode, `--record`, `on_loss: go_on`, the other forms of conversion with weights kept
  (Transformers, roles, parts of a body without `--serve`), and given inputs.

It was tried with 300 drawn cases on a made-up mesh model (2 to 6 devices, in one network or in a row, one or two lost and back
at random times): 233 ran to the end with every answer within the tolerance, 26 ended with `E_NO_FALLBACK` because the map named
no other device for the global model, and in 41 the conversion itself was refused for its settings. All of it is simulated on one computer.

## A loss is noticed by the messages of every step (2027-01-01, issue #643)

By default a device is lost when nothing was heard from it for three heartbeat intervals, 0.3 s. A controller that runs 50 times a second goes on
for 15 steps on a lost device's last values in that time. With `heartbeats: messages` in `runtime.yaml` every message a device sends
counts as its heartbeat, and the device is lost after `lost_after_steps` steps without one (default 3, so 0.06 s at 50 steps a second).

- **No message is added** for a device that sends something in a step. One that has nothing to send, such as a spare device, sends one heartbeat
  in that step. In the synchronous mode a device that waits for another one still sends its heartbeat.
- **A lost message is no sign of life.** In the realtime mode, with `drop_rate`, a device of which every message of a step was lost is silent in that step.
  Silent for too long, it is taken as lost although it runs, and its next message brings it back. The report counts these false
  alarms, and the statistics hold every loss with the time it was noticed after (`losses[]`).
- **The default stays.** The shorter time is not better everywhere: a false alarm costs two switches, and where no other device can take the
  part over, it ends the run with `E_NO_FALLBACK` (with `on_loss: go_on` it does not).
- **Not modelled:** a way's latency is not added to the time until a loss is noticed, and all devices are taken to notice it in the same step.
  The time until the part has been taken over is longer: in the realtime mode of a simulation by `switch_margin_steps`.

False alarms in 5,000 steps with no device lost (one seed, simulated on one computer):

| Computation | Messages lost | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---|---|---|---|
| heat on a line, 4 devices; the two at the ends send 1 message a step | 1% | 99 | 2 | 0 | 0 |
| | 10% | 980 | 94 | 6 | 0 |
| | 30% | 2908 | 673 | 184 | 50 |
| made-up controller of 4 parts; every device sends 3 or more a step | 1% | 0 | 0 | 0 | 0 |
| | 10% | 8 | 0 | 0 | 0 |
| | 30% | 246 | 9 | 0 | 0 |

They fit what independent losses give: with the probability `p` of losing a message and `m` messages a step, a device is silent for `n` steps
in a row with the probability `p^(m n)`. On a real radio losses come in bursts, which makes false alarms more frequent than this.

## What is lost is gone in the simulation too (2027-01-01, issue #626)

An independent check found that the runs which simulate losses took nothing away: a lost device's values stayed in place, and lost
messages were only counted. Such a run reports the right events and cannot show that the recovery works. Since #626:

- **A device that stops takes its values with it.** Its units are not a number from then on, except for the values another
  device had received from it. What it held of the others' saves is gone too; a part of a save that no device holds any more
  cannot be gone back to. In training, the parameters before the step at hand are dropped.
- **A lost message is not at its receiver.** In the synchronous mode it is sent again until it arrives, and a step is computed with the messages
  that arrived. After 1,000 sends of one message the run stops with `E_MODE_UNSUPPORTED`. `resent` counts every repeated send; before, it counted at most one
  per message.
- **The return of a network's strength** to the declared one, after a hundred arrivals in a row, is a change of `resource.yaml` like any other:
  it is in the statistics, and the plan is made again. Arrivals are counted without `drop_rate`, too.

**What this changed.** Going back to a save and starting again gave the same bits as before. Two things had depended on values that were gone:

- `reconstruct` made up a part from the newest values of its border, which nobody had received. It now uses the last ones sent, which are
  one step older. The result is approximate, as before, and differs from the earlier one.
- A global component with units of its own (only in a coupling graph given directly) went on with its state after the loss of its device. No
  save holds that state. It now goes on from the values the parts got last, which are approximate, and `W_DEGRADED` says so. With
  `rollback`, when a part is lost with it, the run starts from step 0.

**What a run shows, and what holds by construction** (all in one process on one computer):

| Property | Shown by a run |
|---|---|
| going back to a save, or to the start; making up a part (heat, wave, vibration, airflow) | yes: without it the values are not a number, or differ |
| the same for converted models that read their own outputs, and for training | yes |
| sending lost messages again (heat, wave, vibration, airflow, `poisson`) | yes: without the message the step cannot be computed |
| a part computes a synchronous step of a problem file from its own memory | no: the run keeps one array of all values, and checks that the table of messages that arrived brings every value a part reads |
| sending lost messages again in an inference and in the forward and backward pass of training, for a model of operators (since #663) | yes: every device computes by itself, and without the message it stops with an error |
| the same for the update of training, which is made in one place and sends nothing in the simulation | no |
| the same for a dense network (`.dynm`) and for a coupling graph given directly | no: the sends are counted, and the computation does not use them |
| sending lost sums and corrections of a global component again (`poisson`; since #663) | yes: without them a round has no correction, and the solve takes other iterations to other bits |
| the same in the realtime mode | no: there the sums arrive late and are never lost |
| all devices agree on a loss and on the step of a switch; a save arrives whole | no: assumed |
| a record holds every message the replay needs (since #672) | yes, for problem files in both modes and for converted controllers: without a message, its arrival, or an input the replay differs or stops |
| what sending again takes in time (since #663) | modelled: per lost message the latency of its path there and back, for the messages of a step at the same time. The step takes that much longer on the simulated clock, in whole rounds, and the statistics give the sum (`resend_wait_s`) |

**A limit of the comparison.** On a small heat problem a part that holds little of the total can be replaced by zeros and the result stays
within the tolerance of the realtime mode. Such a run does not show how good a reconstruction is; the test that compares it with the straight line between
the values received does.

**What the time of sending again leaves out** (#663): the time the bytes take on the network, a sender that waits longer than one way there and back before
it sends again, and lost acknowledgements. In an inference and in training the messages of two devices follow each other, and those of different pairs count
as sent at the same time, so the figure is a lower bound there. In the realtime mode nothing is sent again. With `clock: system` the time is only counted.

## A record is replayed from what it holds (2027-01-01, issue #672)

In the synchronous mode the replay computed every part with the values of all others at hand, so a message missing in a record did not show. Now the others'
values are not a number there. Two records turned out to lack something, and were completed:

- **After a flow turned round** the run exchanged the way the plan has prepared, and the record (and the simulated losses) went by the old direction. Both go by the
  exchange of the step now. The plan sends both ways then, so half of these messages are not needed by the step.
- **Places with small steps** send the sum of a face's flux over the small steps, which the values of the units do not say. The record holds these sums (`flux` lines).

The form of the record is version 2. A record of version 1 does not say all that a part received, so `dyne replay` refuses it (decided 2027-01-02). With
`--old-record` it is replayed as before, every part seeing all values; the text then says that the steps are not shown to be right, and a replay without a
difference gives `"first_difference":"not_known"`, never `null`, and ends with the exit status 3: not 0, so that a script that reads only the status cannot take it for
equal, and not 1, which is a difference or an error (decided 2027-01-02). The version is the first line of the file: a record of version 2 that lost its messages and whose
first line was changed is refused in the same way. *Alternative:* replay it with a note, as at first; whoever reads only the result took it for equal.
Older versions of dyne do not read version 2.

**The realtime mode and converted controllers** replay on paths of their own, which were examined with the same test and had no such gap:

- In the realtime mode the parts are computed together, and the record says when each message arrived. A message taken out of the record makes the
  replay stop or differ. What was not looked at were the recorded values: a message with another value than its sender had now stops the replay,
  as long as the states before it are the record's.
- Of a converted controller the record holds the inputs and of which step every used value is, not the messages. Without one of either, or with another step,
  the replay stops or differs.
- A message that brought nothing new (the same numbers as before, or zeros) makes no difference when the record calls it late or lost.

**Simulated losses and several computers (#625) are not mixed** (decided 2027-01-01). Lost messages and their resends are simulated for devices inside one
computer. Between computers the messages go over TCP, which sends again what the network loses; a broken connection is made again or ends the run.
`dyne run --on` together with `--runtime` is therefore refused, and so is `oprun::turns::go` with both hooks. *Alternative:* losses simulated on top of TCP; they
would say nothing about the network that is really there.

## A lost device without a part still changes what the sensors send (2027-01-02, issue #689)

When a device is lost that holds no part, the fallback plan is the plan as it is: nothing moves and nothing is searched again. Three figures
of the traffic can change all the same, and they were copied: the amount that would be collected on one device, if the lost one was the fastest;
what devices work out from their sensors, if the lost one has a sensor; and both, if it held the global component and its places wait.
`dyne verify` works the figures out from the inputs and refused the directory.

The figures are now counted again for such a loss, by the function that counts them for every plan (`Traffic::sensors`), and `dyne verify` uses
the same for a plan that lost a solve's global component. What is needed for it is taken before the matcher's tables are given back, so the
memory a split with many devices takes stays as it was. *Alternative:* split again without the device; this could move parts for the loss of a device that
does nothing, and costs a search.
