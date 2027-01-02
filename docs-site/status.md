# Status and limits

**Research prototype (v0.x).** The library itself is almost complete; interfaces still change without notice. The `dyne` command was checked only with several devices simulated on one computer, not yet with several real ones. As of 2027-01-02.

## What does not work yet, or only in part

| What | State |
|---|---|
| Runtime for GPUs | **In progress.** Dyne splits AI models and physics simulations for GPUs, but its runtime computes on CPUs. A run for a map of GPUs computes on the CPU of your PC. Code that computes the parts on a GPU (`crates/dyne-gpu`) is in the repository; it has not been run on a GPU yet |
| Runtime for microcontrollers | **In progress** for what the `dyne` command makes: it writes WebAssembly modules for heat, waves and vibration (also around solid cells), transport by a flow (also one that changes during the run), diffusion that differs by axis, diffusion of fourth order, a field that drives another, airflow in two and three dimensions (not around solid cells yet), and the Poisson equation, whose global component runs on a computer. They were checked on one PC, divided and with messages, on simulated microcontrollers and with the C code of the firmware. None has run on a real board yet. The earlier runtime of this repository has run on boards ([below](#results-on-boards-with-the-earlier-runtime)) |
| Several computers | **Tried on one computer only.** `dyne run --on` runs a split made with `--parts` on several computers ([guide](guide/split-with-dyne.md#run-the-parts-on-several-computers)). It was tested with several processes on one PC, not yet on two real computers. All other runs are on one PC ([how far the parts are kept apart](#what-a-run-on-one-pc-shows)) |
| Small models of a Structure-Native Model on microcontrollers | **In progress; not on a real board yet.** A model converted by training gets a file for every small model, whose memory is counted; the global model runs on a computer. Checked on one PC, divided and with messages, on simulated microcontrollers and with the C code of the firmware. Not for conversions that keep their weights |
| Several parts on one device, computed one after another | **Works on CPUs** for inference with ONNX models and for heat, waves, vibration and airflow (`--parts`). **Planned** for training, for other problems and on microcontrollers |
| Running in parallel and one after another, combined | the same |
| Going on without a takeover when a device is lost | **Works** for heat, waves, vibration, airflow, transport by a flow and the Poisson equation (`--on-loss go_on`) and for models converted by training (`on_loss: go_on` in `runtime.yaml`), in one process on one PC. The other physics simulations cannot run with lost devices at all yet. Not possible where every part is needed for an answer: models split exactly, training, and conversions that keep their weights |
| Numerical stability in the realtime mode | **Hard to guarantee**, see below |

## Numerical stability

What Dyne guarantees depends on the run. `plan.json` states it (`guarantees.stability`).

| Run | What holds |
|---|---|
| Physics simulation with a known condition on the time step, synchronous mode | Dyne checks the condition before the run and refuses a step that breaks it (`E_UNSTABLE`). The split run has the bits of the run on one device, so splitting adds no instability. For airflow the known condition is necessary but not sufficient, and Dyne warns (`W_STABILITY_UNVERIFIED`) |
| Problem solved by iteration (Poisson), synchronous mode | the run ends when the remaining error is within the tolerance; if it does not get there, it stops with an error |
| AI model used once per input | the question does not arise: nothing is fed back |
| AI model that reads its own output again | Dyne refuses it unless a bound can be shown or you accept the risk (`--allow-unverified`) |
| **Realtime mode** | **no general guarantee.** For heat conduction and for transport by a constant flow, in floating point, late or lost values cannot make the run grow without bound. This does not cover a run with the global model that balances what was lost (`--convert-mode solvers`). For everything else the condition was checked only for values that arrive in time, and Dyne warns (`W_STABILITY_UNVERIFIED`). Where it can be computed, a run reports how far it is from one device |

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
| Inference with ONNX models, also in turns (`--parts`); inference with a small dense network (`.dynm`); conversions by training; conversions that keep the weights of a network that passes messages, and of Transformers in the synchronous mode | one thread for each part. It has only its own values, and gets the others as messages |
| Heat, waves, vibration, airflow and Poisson; training of a small dense network (`.dynm`); models divided by roles, and in the realtime mode those divided by the parts of a body | one process computes all parts. Values of another part are read only after they were handed over; if one is missing, the run stops. For heat, waves, vibration and airflow the values of all parts lie in one array and are computed in one loop: only this bookkeeping keeps the parts apart |
| Training of ONNX models | the steps are computed in one run. With `--verify-single` every step is computed again by one thread for each part, as in the first row, and compared. Where the parameters are on disk, or the parts would together need more than 12 GiB, one computation is taken instead, and the run says so. `--verify-single` cannot be combined with `--save` or `--resume`. The parameters are updated in one place, and sending the updated ones is only counted |
| **Models with operators that ONNX Runtime computes** | **not kept apart yet.** One computation runs, and Dyne counts what each device would hold and send. The result agrees with one device within the stated tolerance; that has not been measured with separated parts ([#636](https://github.com/physical-edge-native/dyne/issues/636)) |
| A lost device; a lost message in the synchronous mode | simulated in one process; what is lost is really gone. A stopped device takes its values with it, except those that others had received. A lost message is not at its receiver until it is sent again. For physics simulations all values lie in one array, and there is one copy of the saved state: which device still has what is bookkeeping. **Still only counted:** the lost messages of small dense networks (`.dynm`) and of coupling graphs given directly, and what the update of the parameters sends in training. The training of an ONNX model with a lost device is one computation, as without one; its parts compute by themselves only while messages are being lost, and the run does not say which of the two it was. That all devices agree on a loss is assumed |
| Replay of a recorded run (`dyne replay`) | in the synchronous mode a part computes only from its own values and the recorded messages. In the realtime mode, and for converted controllers, the replay computes all parts together from the whole state |

### Public models checked with separate parts

Until 2 January 2027 every divided run of an ONNX model was one computation that only counted what each device would send. Since then `dyne run` computes a model whose operators are all Dyne's own with separate values for each part; the table above says what is still one computation. These public models were computed again in this way, split exactly into four parts ([record](https://github.com/physical-edge-native/dyne/blob/main/docs/2027-01-02-public-models-with-separate-parts.md)):

| Model | Inference | One training step |
|---|---|---|
| ResNet-18 | the bits of one device | the bits of one device |
| DistilBERT | the bits of one device | the bits of one device |
| Depth Anything 3 Small | the bits of one device | the bits of one device |
| SmolVLA | the bits of one device | not run |
| **GraphCast, π0** | **not checked in this way yet** | **not checked in this way yet** |

The inputs were random numbers: this checks the split, not what the models are good for. Which part sends which number comes from one table made for all parts together, and the bytes that such a run prints are computed from that table, not counted when a message is sent.

## How far the tests go

**Some acceptance tests are weak: they would pass although the implementation is broken.** The acceptance tests follow Dyne's specification and are not public. On 2027-01-01 an AI assistant that had not worked on the library checked them, by breaking copies of the library on purpose; the tests that take long were read and not run. About half of them would still pass with some such break. That does not mean that the library is wrong in these places; it means that these tests do not show that it is right.

Tests in the repository now plant such faults and require that Dyne reports them: a number that is not sent between two parts of an ONNX model or of a converted Transformer, a training step whose parts do not agree with it or that leaves its bound, and a part that fits on no device. Other tests compare Dyne with values worked out in the test itself: heat, waves, the Poisson equation, a training step's gradients, stability limits, and which split is chosen. Of the ONNX project's 554 tests of single operators, 354 give the bits of one device when divided over two devices (110 of them only after their settings were stored in the model); in 107 of these the two devices exchange values. 200 stop with an error, mostly for a number type that Dyne does not compute in; none gives a wrong value ([details](https://github.com/physical-edge-native/dyne/blob/main/docs/2026-12-28-public-model-operators.md#the-official-tests-of-single-operators-divided)). Every error code is provoked once. Some of these tests cover small problems only. The other weak tests are still to be repaired.

## Which modes go together

| Mode | Limits |
|---|---|
| Realtime mode | physics simulations, and small dense networks in a `.dynm` file split exactly; models converted by training, models of message passing that keep their weights, and models divided by roles (`--roles-file`) or by the parts of a body (`--limbs-file`). Also Transformers whose tokens have places. Not for ONNX models split exactly |
| Conversion into a Structure-Native Model | inference only |
| Going on after the loss of a device | physics simulations: heat, waves, vibration, airflow, transport by a flow and the Poisson equation, not with a balancing global model (`--convert-mode solvers`). Converted models: in the synchronous mode only; of those that keep their weights only networks that pass messages |
| Replacing a small model by a solver | in conversions made by training, the solvers of linear equations: heat, waves, vibration, flow in a direction, diffusion that differs by axis, and diffusion of fourth order; and airflow (`lbm`) |
| Parts for microcontrollers | the physics simulations named in the first table, and models converted by training |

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
- **The split is found by a search.** It is not always the one with the shortest estimated step time.
- **Losses cost time.** In the synchronous mode devices wait for missing messages, so loss becomes delay and not error.
- **Honest devices only.** The guarantees assume faults (loss, delay, devices that fail), not attacks. Authentication is future work.
- **No claim of superiority** over centralised or GPU-based systems, and no attempt to replace packages for computational fluid dynamics.

Open work: [issues on GitHub](https://github.com/physical-edge-native/dyne/issues).
