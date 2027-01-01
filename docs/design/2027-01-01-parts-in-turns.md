# Parts computed in turns: more parts than devices

Issues #570 (parts in turns), #571 (the time estimate) and #572 (resuming). Written by an AI assistant (Claude Code),
2027-01-01, before the code. What was to be built is the maintainer's decision of 2027-01-01; how, below, is the
assistant's.

## The decision

A split is described by two numbers instead of one:

- **devices**: how many compute at the same time;
- **turns**: how many parts each of them computes one after another.

There are `devices x turns` parts. One turn is today's parallel run, one device with several turns is a queue, and anything
else is a mixed run. There is **one mechanism**: in a turn every device loads its part, all devices compute and exchange
values as in a parallel run, and what later turns need is kept. A parallel run is the case without a second turn.

### Neural networks

1. The devices share every operator: its result is cut into consecutive pieces by the devices' speeds, along the first
   dimension, the last one or the rows. The estimate decides which. (Changed on the same day, see below.)
2. The model's operators, in the order in which they are computed, are cut into turns. In each turn, the weights a device
   reads and the values it holds must fit in its memory. Values flow from a turn to later turns only, so every part is
   loaded once per inference.
3. An operator whose weights alone are too large for a device is computed with its weights read from the file in pieces.
4. If two turns fit side by side, the next part is loaded while the present one computes.

*Other way considered:* let the matcher place units on `devices x turns` imaginary devices. It cuts a layer into rows or
columns as readily as it cuts between layers. Two parts that need each other's values in every layer would then have to be
loaded again for every layer.

*Changed after the first runs:* the division was to be the matcher's, as for a plan. The matcher divides a model as a
whole, and for a transformer on two devices it gave the first layers to one and the last to the other. That sends little,
but one inference goes through the layers one after another, so one device always waited: two devices took as long as one.
Sharing every operator sends more and lets all devices compute at the same time.

### Physics

The grid is cut along its last axis into slabs. The state is in two files; a round of `k` steps reads one and writes the
other. A turn loads a slab with a border of `k` layers, computes `k` steps, and stores the slab without the border; after the
first step one layer of the border is no longer right, after `k` steps all of it. The values are those of `k` single steps,
and the border is computed twice. `k` is chosen by the estimate. `dyne-native-flow3d` already does this for the airflow with
boxes (#487); here it is for the built-in solvers that `dyne` runs (heat, wave, vibration, lattice Boltzmann). Slabs were
taken over boxes because their borders lie together in the file; the price is that a slab holds whole layers, so a device
needs memory for a few of them.

### The estimate and the proposal

`dyne partition --parts auto` compares every number of devices, with as few turns as memory allows, and takes the shortest
estimated time. If the whole fits on one device, it is not split. `--parts N` states the number of parts. Without
`--parts`, nothing changes: a split that does not fit stops with `E_INFEASIBLE_MEMORY`, and the message then names the
option and the estimated time.

The estimate adds, per turn, the longest load, the computation, the exchange over the network and the storing. It uses the
devices' `flops` and two new optional figures of the device map for reading and writing storage. `dyne measure` measures
them for the computer it runs on.

A plan is refused for its time only if `--time-limit` is given. The option is required for a computation with a fixed
period: `--mode realtime`, `--recurrent`, and `--periodic`, with which the user says so. Dyne cannot know it otherwise.

### Resuming

`dyne run --save DIR` writes the state after turns (inference, physics) or steps (training); `--resume DIR` goes on from it.
A save is written beside the last one and takes its place only when complete. It names the SHA-256 of the plan, the model and
the inputs, and of its own contents.

## Pass conditions

Fixed before measuring. A condition that is not met is reported as not met.

| | Condition |
|---|---|
| P1 | The outputs of queued and mixed runs equal those of the run on one device bit for bit, for dense, attention, convolution and graph models in 32 and 64 bits, and for heat, wave, vibration and airflow. |
| P2 | A run on one device with a limit of `M` bytes has a peak memory (Linux, `VmHWM`) of at most `M` plus what the same program needs for a model of almost no weights. The model is at least 4 times `M`. |
| P3 | **Aim:** the time the run waits for loading and storing is not longer than the time it computes. Measured for a transformer, a convolution network, a dense network and heat, with the files not in the system's cache. |
| P4 | The estimate, with figures from `dyne measure`, is between 1/1.5 and 1.5 times the measured time for each of these models. |
| P5 | Plans and results of everything that works today keep their bytes. |
| P6 | A process killed at 20 random moments and resumed each time ends with the bits of an uninterrupted run: inference, training, physics. |

Not covered by these: real networks (the devices of a mixed run are threads of one process, and the time on the network is
computed from the device map), GPUs, and microcontrollers. On a microcontroller weights can be read from flash again and
again, but values that change must stay in RAM, because flash wears out with writing.

## Order of work

1. Queued and mixed inference with the estimate. 2. `dyne measure` and the comparison with measured times. 3. Physics.
4. Resuming, for each of them.
