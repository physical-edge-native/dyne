# Status and limits

**Research prototype (v0.x).** The library itself is almost complete; interfaces still change without notice. As of 2027-01-01.

## What does not work yet

| What | State |
|---|---|
| Runtime for GPUs | **In progress.** Dyne splits AI models and physics simulations for GPUs, but its runtime computes on CPUs. A run for a map of GPUs computes on the CPU of your PC |
| Runtime for microcontrollers | **In progress** for what the `dyne` command makes: it writes WebAssembly modules for heat, waves, vibration, 3D airflow and transport at a constant speed, checked on simulated microcontrollers only. The earlier runtime of this repository has run on boards ([below](#results-on-boards-with-the-earlier-runtime)) |
| Several computers | **Not checked yet.** A split runs on one PC ([how far its parts are kept apart](#what-a-run-on-one-pc-shows)). Nothing sends the parts to other computers yet |
| Small models of a Structure-Native Model on microcontrollers | **Never run yet.** A converted model cannot be written out for microcontrollers |
| Several parts on one device, computed one after another | **Planned.** Every device has one part. A model that does not fit stops with `E_INFEASIBLE_MEMORY` |
| Running in parallel and one after another, combined | **Planned** |
| Going on without a takeover when a device is lost | **Planned** |
| Numerical stability in the realtime mode | **Hard to guarantee**, see below |

## Numerical stability

What Dyne guarantees depends on the run. `plan.json` states it (`guarantees.stability`).

| Run | What holds |
|---|---|
| Physics simulation with a known condition on the time step, synchronous mode | Dyne checks the condition before the run and refuses a step that breaks it (`E_UNSTABLE`). The split run has the bits of the run on one device, so splitting adds no instability |
| Problem solved by iteration (Poisson), synchronous mode | the run ends when the remaining error is within the tolerance; if it does not get there, it stops with an error |
| AI model used once per input | the question does not arise: nothing is fed back |
| AI model that reads its own output again | Dyne refuses it unless a bound can be shown or you accept the risk (`--allow-unverified`) |
| **Realtime mode** | **no general guarantee.** For heat conduction and for transport by a constant flow, in floating point, late or lost values cannot make the run grow without bound. For everything else the condition was checked only for values that arrive in time, and Dyne warns (`W_STABILITY_UNVERIFIED`). Where it can be computed, a run reports how far it is from one device |

What is proven and what is open is on the page [Theory](theory.md).

## When the result equals one device's

| Run | Result |
|---|---|
| Exact split, inference and training (default) | the same bits as Dyne's run on one device |
| Training with `--train-guarantee deterministic` | the same bits every time the same split runs; may differ from one device by rounding |
| Realtime mode, or lost values estimated from neighbours | approximate; the difference is reported where it can be computed |
| Operators run by ONNX Runtime | within a stated tolerance |
| Conversion that keeps the weights | within a stated tolerance, or approximate if distant values are summarised |
| Conversion by training | another model; judged by a measure on recorded data |

"One device" means Dyne's own runtime. Other runtimes add up in another order and differ by rounding.

## What a run on one PC shows

Not every run keeps the parts apart in the same way, so the comparison with one device does not always show the same.

| What runs | How the parts are kept apart |
|---|---|
| Inference with a small dense network (`.dynm`); conversions by training; conversions that keep the weights of a network that passes messages | one thread for each part. It has only its own values, and gets the others as messages |
| Heat, waves, vibration, airflow and Poisson; training of a small dense network (`.dynm`) | one process computes the parts one after another. Values of another part are read only after they were handed over; if one is missing, the run stops |
| **Models from ONNX files split exactly (inference and training); conversions of Transformers that keep the weights** | **not kept apart yet.** One computation runs, and Dyne counts what each device would hold and send. That the bits equal one device's follows from the fixed order of computation; it has not been measured with separated parts (in progress, [#636](https://github.com/physical-edge-native/dyne/issues/636)) |
| **A lost device; a lost message in the synchronous mode** | **only recorded.** The lost device's values are not really taken away, and lost messages are counted. That recovery works when they are really gone is not shown yet ([#626](https://github.com/physical-edge-native/dyne/issues/626)) |

## Which modes go together

| Mode | Limits |
|---|---|
| Realtime mode | physics simulations, and small dense networks in a `.dynm` file split exactly; of the converted models only robot controllers divided by body parts; not for other ONNX models |
| Conversion into a Structure-Native Model | inference only |
| Going on after the loss of a device | not for conversions that keep their weights |
| Replacing a small model by a solver | the heat solver, in conversions made by training |
| Parts for microcontrollers | the physics simulations named above; not Poisson |

## Speed

Dyne adds up in one fixed order so that a split has the bits of one device, and its operators are not optimised yet. For the parts of π0 they took 9 to 20 times as long as ONNX Runtime on one thread of a CPU ([record](https://github.com/physical-edge-native/dyne/blob/main/docs/2026-12-31-pi0-by-roles.md)). How much of that comes from the fixed order has not been examined. The step time in a plan is an estimate from the figures in the device map, not a measurement.

## Results on boards, with the earlier runtime

These runs used the firmware and solvers of this repository from before the `dyne` command.

| What | Result | Where |
|---|---|---|
| 2D wave equation on 4, 8 and 16 ESP32 (81 × 81 grid, 400 steps) | every device's region equals the single-solver solution bit for bit, also with 30 % of received messages dropped | boards, 2026-11-21 |
| ESP32 losing power during a run | neighbours report the silence within about 10 s and wait; the device does not rejoin the computation yet ([#131](https://github.com/physical-edge-native/dyne/issues/131)) | boards, 2026-11-21 |
| Seven accelerometer and gyroscope modules ([report](results/imu-2026-11-21.md)) | analysed on a PC; the fusion solver has run on the record in the simulator only | boards, 2026-11-21 |
| Four ESP32 on batteries with temperature sensors, 4 runs of about 33 minutes | all completed without restart | boards |
| ESP32 WebAssembly interpreter (WAMR) | all digits match the PC | boards |
| 1D heat on 2 to 16 devices, 2D heat up to 4 × 4 | the same bits, also under loss, delay, partitions and replacement | simulator, CI |

The results with a room's digital twin are in [biot](https://github.com/physical-edge-native/biot).

## Other limits

- **A speed limit set by the network.** With exchange between neighbours only, information crosses one region per exchange. Following a field in real time requires region size ÷ exchange delay to exceed the speed at which the physics propagates. With the radio delays measured so far this excludes fast phenomena such as sound.
- **Losses cost time.** In the synchronous mode devices wait for missing messages, so loss becomes delay and not error.
- **Honest devices only.** The guarantees assume faults (loss, delay, devices that fail), not attacks. Authentication is future work.
- **No claim of superiority** over centralised or GPU-based systems, and no attempt to replace packages for computational fluid dynamics.

Open work: [issues on GitHub](https://github.com/physical-edge-native/dyne/issues).
