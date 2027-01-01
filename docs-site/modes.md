# Modes

This page lists the modes of Dyne. Dyne has many uses, so there are many settings. **You do not have to choose from the table:** follow the flow chart for your kind of user below.

- **User 1** wants to train, run or compute, on the devices at hand, a Physical AI model or a physics simulation that asks for an expensive GPU, and wants exact results.
- **User 2** wants to split a Physical AI model into pieces small enough for the CPUs, microcontrollers and existing IoT devices on site, losing as little performance as possible.

| No. | Branch | Modes (★ = default) | What it does | Mainly for | How to ask for it |
|---|---|---|---|---|---|
| 1 | What is computed | AI model | splits a Physical AI model | users 1 and 2 | `model.onnx`, `model.dynm` |
| | | Physics simulation | splits the computed region, for example of the airflow in a room | users 1 and 2 | `problem.toml` |
| 2 | How it is split | Exact split (model parallelism) ★ | splits without changing the model's weights or what is computed; the result equals the original model's | user 1 | `--ai-mode exact` |
| | | Conversion into a Structure-Native Model | remakes the model as small models that talk only to their neighbours, and one global model | user 2 | `--ai-mode structure-native` |
| 3 | Task for an AI model | Inference ★ | computes with a trained model | users 1 and 2 | `--task infer` |
| | | Training | updates the model's parameters | user 1 | `--task train` |
| 4 | Reproducibility of training | Strict | the result must equal the one of the unsplit model | user 1 | `--train-guarantee bit_exact` ★ |
| | | Repeatable | it is enough that the split model gives the same result every time | user 1 | `--train-guarantee deterministic` |
| 5 | What a Structure-Native Model consists of | All AI models | the global model and the small models are AI models | user 2 | — |
| | | Some physics simulations | some of the small models are classical physics simulations | user 2 | `dyne replace` |
| | | All physics simulations | the global model and the small models are physics simulations | user 2 | — |
| 6 | How a model is converted | Keep the weights | uses the original model's weights as they are; no training | user 2 | `--convert-mode inherit` |
| | | Train again (distillation) | trains the small models and the global model (students) with the original model as the teacher | user 2 | `--convert-mode train` |
| 7 | Use of the devices | Parallel: all devices ★ | spreads the model over all devices you gave, by their computing power | users 1 and 2 | `--set parts=all` |
| | | Parallel: the best number of devices | Dyne chooses the number of devices that gives the most computing power in total | users 1 and 2 | `--set parts=auto` |
| | | One after another (planned) | one device computes the parts in turn | user 1 | — |
| | | Parallel and one after another (planned) | several devices get several parts each and compute theirs in turn; also for models larger than the memory of all devices together | user 1 | — |
| 8 | How it runs | Synchronous mode ★ | waits until the neighbours' values have arrived | users 1 and 2 | `--mode exact` |
| | | Realtime mode | uses the last value received when the newest one has not arrived | user 2 | `--mode realtime` |
| 9 | When a device is lost | Start again ★ | another device takes over the lost one's work, and the run starts from the beginning | users 1 and 2 | `--recovery none` |
| | | Return to the last save | another device takes over, and the run goes on from the last saved state | users 1 and 2 | `--recovery rollback` |
| | | Estimate from the neighbours | another device takes over, and the lost values are estimated from the neighbours' | user 2 | `--recovery reconstruct` |
| | | No takeover (planned) | the lost device's work stops, and the other devices go on | user 2 | — |

The options belong to `dyne partition`, except `dyne replace`. A star marks what you get without the option. A mode can be used with many others but not with all: where a combination is not supported, the command stops with an error that says so. [Status and limits](status.md#which-modes-go-together) has the list.

## Files for the examples

To try the commands on this page, put these files into one folder. All runs are on your PC, which simulates the three devices.

```yaml device.yaml
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [pc0, pc1, pc2]}
devices:
  - {id: pc0, class: cpu, memory_bytes: 17179869184}
  - {id: pc1, class: cpu, memory_bytes: 17179869184}
  - {id: pc2, class: cpu, memory_bytes: 17179869184}
```

```toml heat.toml
[problem]
kind = "heat"
grid = [16, 12]
spacing = 0.1       # m
dt = 0.001          # s
steps = 1500

[coefficients]
alpha = 0.5         # m^2/s
```

The small AI models come from the repository:

```sh
cp path/to/dyne/crates/split-actor/models/test-67-48-48-8.dynm policy.dynm
pip install numpy onnx
python path/to/dyne/examples/structure-native/make_models.py models
```

`policy.dynm` has the size of a robot's walking policy. `models/` gets a network over a mesh (`mesh.onnx`) and a network that turns a field into the next one (`field.onnx`). Their weights are random or made up: they show the commands and compute nothing useful. Use your own `model.onnx` in their place.

`--verify-single` compares the split run with one device. In all examples on this page where it is used without a lost device, the parts really exchange the values they need. With your own ONNX model split exactly, they do not yet: see [what a run on one PC shows](status.md#what-a-run-on-one-pc-shows).

## User 1

```mermaid
flowchart TB
    U1(["User 1"]) --> Q0{"What is<br>computed?"}

    Q0 -->|"AI model"| S1["Exact split<br>(model parallelism)"]
    Q0 -->|"Physics simulation"| S2["Split of the<br>computed region"]

    S1 --> Q1{"Which task?"}
    Q1 -->|"Inference"| T0["Inference"]
    Q1 -->|"Training"| Q2{"Exactly equal<br>to one device?"}
    Q2 -->|"Yes"| T1["Equal<br>bit for bit"]
    Q2 -->|"No<br>(for large models)"| T2["The same result<br>every time"]

    T0 --> Q3{"Which devices?"}
    T1 --> Q3
    T2 --> Q3
    S2 --> Q3

    Q3 --> W1(["All<br>I gave"]) --> P1["Run in parallel"]
    Q3 --> W2(["The fastest number,<br>chosen by Dyne"]) --> P1
    Q3 -.->|"One"| P2["Run one after another<br>(planned)"]
    Q3 -.->|"Several, but<br>too little memory"| P3["Parallel and one<br>after another<br>(planned)"]

    P1 --> R["Synchronous mode"]
    P2 -.-> R
    P3 -.-> R
```

### AI model: inference

```console
$ dyne partition policy.dynm --devices device.yaml -o infer
infer: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 96 units
part 1 on pc1: 30 units
part 2 on pc2: 45 units
fallback plans for the loss of a device: 3 of 3, in fallback/; one inference leaves no state to save for the next
$ dyne run infer --verify-single
network: one inference (3 steps) of the input of seed 1
3 parts ran 3 steps; sha256 of the final values 22582caafc51174ce6e07e11339ecfc2183f7995343c6ac196b8ca6b9e3687ed
interface 0, part 0 to part 1: 1 exchanges of 536 bytes
interface 0, part 0 to part 1: 1 exchanges of 232 bytes
interface 1, part 0 to part 2: 1 exchanges of 232 bytes
interface 2, part 1 to part 2: 1 exchanges of 152 bytes
interface 2, part 1 to part 2: 1 exchanges of 88 bytes
largest absolute value: 1.4201609352600728
equal to one device bit for bit: yes
```

### AI model: training, equal to one device bit for bit

```console
$ dyne partition policy.dynm --devices device.yaml --task train -o train
train: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 100 units
part 1 on pc1: 34 units
part 2 on pc2: 37 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run train --steps 3 --verify-single
training: 3 steps of sgd on a batch of 1 (inputs of seed 1, targets of seed 2), rate 1/100, guarantee bit_exact
step 1: loss before the step 4.653485578373465e-1
step 2: loss before the step 3.6688932553237313e-1
step 3: loss before the step 2.9204632096881805e-1
sha256 of the parameters after the last step 90101c2f31e2e3a9a08951fd0c81bfc4f06c2107f71433647512d14df5fd4a50
interface 0, parts 0 and 1: 920 bytes of values forward and 4272 bytes of gradient terms backward in the last step
interface 1, parts 0 and 2: 264 bytes of values forward and 7152 bytes of gradient terms backward in the last step
interface 2, parts 1 and 2: 272 bytes of values forward and 5200 bytes of gradient terms backward in the last step
equal to one device bit for bit (gradients, parameters, optimizer state, every step): yes
3 parts ran 3 steps; sha256 of the final values 90101c2f31e2e3a9a08951fd0c81bfc4f06c2107f71433647512d14df5fd4a50
equal to one device bit for bit: yes
```

### AI model: training, the same result every time

For large models: the parts send each other far less than in the strict mode. The result can differ from one device's by rounding.

```console
$ dyne partition policy.dynm --devices device.yaml --task train --train-guarantee deterministic -o train2
train2: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 98 units
part 1 on pc1: 32 units
part 2 on pc2: 41 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run train2 --steps 3 --verify-single
training: 3 steps of sgd on a batch of 1 (inputs of seed 1, targets of seed 2), rate 1/100, guarantee deterministic
step 1: loss before the step 4.653485578373465e-1
step 2: loss before the step 3.6688932553237313e-1
step 3: loss before the step 2.9204632096881805e-1
sha256 of the parameters after the last step f92d9727fdbf5828db4e17ea4cbcfda9ba96d4a2da191804dbdd4a8ba94cca2e
interface 0, parts 0 and 1: 784 bytes of values forward and 248 bytes of gradient terms backward in the last step
interface 1, parts 0 and 2: 248 bytes of values forward and 248 bytes of gradient terms backward in the last step
interface 2, parts 1 and 2: 256 bytes of values forward and 256 bytes of gradient terms backward in the last step
difference from one device after the last step: loss 0e0 relative, parameters 6.2481554301144724e-18 relative L2
largest difference from one device: loss 0e0 relative, parameters 6.2481554301144724e-18 relative L2
the same bits when the split run is repeated: yes
3 parts ran 3 steps; sha256 of the final values f92d9727fdbf5828db4e17ea4cbcfda9ba96d4a2da191804dbdd4a8ba94cca2e
the same bits when the split run is repeated: yes
```

### Physics simulation

```console
$ dyne partition heat.toml --devices device.yaml -o heat
heat: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run heat --verify-single
problem: heat, 1500 steps, initial pattern "centre_block"
3 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
interface 0, part 0 to part 1: 1500 exchanges of 64 bytes
interface 1, part 0 to part 2: 1500 exchanges of 72 bytes
interface 0, part 1 to part 0: 1500 exchanges of 48 bytes
interface 2, part 1 to part 2: 1500 exchanges of 56 bytes
interface 1, part 2 to part 0: 1500 exchanges of 72 bytes
interface 2, part 2 to part 1: 1500 exchanges of 48 bytes
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

### The number of devices

All examples above use every device of the map. With `--set parts=auto`, Dyne chooses the number that gives the shortest step by its estimate. For a problem this small, one device is fastest:

```console
$ dyne partition heat.toml --devices device.yaml --set parts=auto -o fastest
fastest: 1 parts, 0 interfaces, global component: none
part 0 on pc0: 192 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
note: Devices pc1, pc2 get no part: using them would not shorten the step.
```

**One device computing several parts in turn, and the combination with running in parallel, are planned.** Today a model that does not fit into the memory of the devices together stops with `E_INFEASIBLE_MEMORY`.

## User 2

```mermaid
flowchart TB
    U2(["User 2"]) --> K{"Global and<br>local models are?"}

    K -->|"All AI models"| Q1{"Can the weights<br>be kept?"}
    K -->|"Some local models are<br>physics simulations"| C3["Convert the AI model<br>by training"]
    K -->|"All physics<br>simulations"| C4["Split the region and add<br>a global component"]

    Q1 -->|"Yes"| C1["Convert, keeping<br>the weights"]
    Q1 -->|"No"| C2["Convert<br>by training"]
    C3 --> C5["Replace some by<br>solvers"]

    C1 --> SN["Structure-Native<br>Model"]
    C2 --> SN
    C5 --> SN
    C4 --> SN

    SN --> Q2{"Can it wait for<br>late messages?"}
    Q2 -->|"Yes"| M1["Synchronous<br>mode"]
    Q2 -->|"No"| M2["Realtime<br>mode"]

    M1 --> Q3{"A device<br>is lost?"}
    M2 --> Q3
    Q3 --> W1(["Return to<br>the last save"]) --> H1["Another device<br>takes over"]
    Q3 --> W2(["Estimate from<br>neighbours"]) --> H1
    Q3 --> W3(["Start<br>again"]) --> H1
    Q3 -.->|"No takeover"| H2["The rest goes on<br>(planned)"]
```

### All AI models, weights kept

This works for two kinds of ONNX model: networks that pass messages over fixed lists of edges, and Transformers whose tokens have places. Dyne needs the place of every vertex or token (`places.txt` here). `--representatives 16` gives the connections between the first 16 vertices, which are far apart, to the global model.

```text
$ dyne partition models/mesh.onnx --devices device.yaml --ai-mode structure-native --convert-mode inherit --representatives 16 --places-file models/places.txt -o kept
kept: kind structure_native, 3 small models, 3 neighbour pairs, global model: on pc0, 48 edges between 16 vertices
computes in f32, the model's own format, whatever the devices' numeric
weights inherited, nothing trained; 3 rounds; to agree with the original within 1e-4 (1 + |expected|)
bytes per inference: 4032 between small models, 1152 summaries, 1152 corrections
part 0 on pc0: 52 places
part 1 on pc1: 56 places
part 2 on pc2: 61 places
$ dyne run kept --verify-single
converted model (structure_native), weights inherited: 3 small models, 3 rounds, 1 inferences
part 0 to part 1: 768 bytes per inference
part 0 to part 2: 672 bytes per inference
part 1 to part 0: 768 bytes per inference
part 1 to part 2: 576 bytes per inference
part 2 to part 0: 672 bytes per inference
part 2 to part 1: 576 bytes per inference
global model on pc0: 1152 bytes of summaries, 1152 bytes of corrections per inference from and to other devices
of the bytes between small models, for the edges of set 0 (672 edges): 4032
largest absolute value: ...
against the original model on one device: largest |got - expected| / (1 + |expected|) = ...
```

### All AI models, trained again

Dyne trains the small models and the global model to give the original's outputs. It needs recorded pairs of the original's inputs and outputs (`pairs.txt`) and the place of every input and output (`elements.txt`).

```text
$ dyne partition models/field.onnx --devices device.yaml --ai-mode structure-native --convert-mode train --places 8x8 --elements-file models/elements.txt --data models/pairs.txt --metric-threshold none --max-steps 300 -o trained
trained: kind structure_native, 3 small models, 2 neighbour pairs, global model: on pc0
computes in f32, the model's own format, whatever the devices' numeric
weights trained: one_minus_relative_l2 = ...
part 0 on pc0: 22 places
part 1 on pc1: 20 places
part 2 on pc2: 22 places
$ dyne run trained --verify-single
converted model (structure_native): 3 small models, 1 steps, input from the seed 1
part 0 to part 1: 1 exchanges of 28 bytes
part 1 to part 0: 1 exchanges of 32 bytes
part 1 to part 2: 1 exchanges of 32 bytes
part 2 to part 1: 1 exchanges of 28 bytes
global model on pc0: per step 2 summaries of 4 bytes and 2 corrections of 4 bytes from and to other devices
largest absolute value: ...
equal to the same converted model on one device, every step, bit for bit: yes
```

`one_minus_relative_l2` is 1 minus the relative error on pairs that were not used for training; 1 is perfect. Set the value you need with `--metric-threshold`: a conversion that does not reach it fails. A model converted in this way is **another model**; check it on your task.

### Some small models are physics simulations

Convert by training first, then replace single small models by a solver. This works for the solvers of linear equations: heat, waves, vibration, flow in a direction, diffusion that differs by axis, and diffusion of fourth order. Airflow is planned. Here the original is itself the heat problem:

```console
$ dyne partition heat.toml --devices device.yaml --ai-mode structure-native --convert-mode train --data-gen seed=3,count=64 --direct-conversion forbid --metric-threshold none --max-steps 60 -o mixed
mixed: kind structure_native, 3 small models, 3 neighbour pairs, global model: on pc0
computes in f64, the devices' number format
weights trained: one_minus_relative_l2 ...
part 0 on pc0: 63 places
part 1 on pc1: 63 places
part 2 on pc2: 66 places
$ dyne replace mixed --part 0 --solver heat.toml
part 0: the small model replaced by one step of the heat solver of heat.toml; one_minus_relative_l2 ...
$ dyne run mixed --steps 1 --verify-single
converted model (structure_native): 3 small models, 1 steps, the problem's initial values
part 0 to part 1: 1 exchanges of 88 bytes
part 0 to part 2: 1 exchanges of 40 bytes
part 1 to part 0: 1 exchanges of 88 bytes
part 1 to part 2: 1 exchanges of 56 bytes
part 2 to part 0: 1 exchanges of 40 bytes
part 2 to part 1: 1 exchanges of 56 bytes
global model on pc0: per step 2 summaries of 8 bytes and 2 corrections of 8 bytes from and to other devices
largest absolute value: ...
equal to the same converted model on one device, every step, bit for bit: yes
```

### All physics simulations

A Structure-Native Model always has one global model. Among the physics simulations only the Poisson equation has one today; heat, waves and airflow are split without one, as in the exact split. A global model for them is planned.

```toml poisson.toml
[problem]
kind = "poisson"
grid = [16, 12]
spacing = 0.1
dt = 1
steps = 1

[boundary]
kind = "fixed"
```

```console
$ dyne partition poisson.toml --devices device.yaml -o solve
solve: 3 parts, 3 interfaces, global component: yes
part 0 on pc0: 68 units
part 1 on pc1: 66 units
part 2 on pc2: 58 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run solve --verify-single
problem: poisson, 1 steps, initial pattern "centre_block"
solved by iteration with the global component: 363 iterations (362 sweeps), residual within the plan's tolerance: yes
equal to the same iteration on one device (363 iterations) bit for bit: yes
iterations with the global component: 363; without its correction: 569
relative L2 difference from the plain solve on one device: 1.7212929320494035e-6; within the plan's bound 1.72e-4: yes
3 parts ran 1 steps; sha256 of the final values 9c76e364601500f705b71cf7b739bf9f25bb098936ba87a38b4ea62798f3896d
interface 0, part 0 to part 1: 363 exchanges of 40 bytes
interface 1, part 0 to part 2: 363 exchanges of 80 bytes
interface 0, part 1 to part 0: 363 exchanges of 40 bytes
interface 2, part 1 to part 2: 363 exchanges of 56 bytes
interface 1, part 2 to part 0: 363 exchanges of 80 bytes
interface 2, part 2 to part 1: 363 exchanges of 56 bytes
largest absolute value: 0.051297445945135314
with a global component the comparison is the plan's residual tolerance: yes
```

### Synchronous or realtime mode

All examples so far run in the synchronous mode. In the realtime mode no device waits, and the result is no longer that of one device. The run reports the difference:

```console
$ dyne partition heat.toml --devices device.yaml --mode realtime -o realtime
realtime: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run realtime
problem: heat, 1500 steps, initial pattern "centre_block"
mode realtime: every part goes on with the newest values that have arrived; a message arrives after its sender's computation and its path's latency
3 parts ran 1500 steps; sha256 of the final values e8b4eecd484269f5d5fee49cf5d80403810e7803249a316d4a220d7d12b8b78b
interface 0, part 0 to part 1: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.860e-5 steps)
interface 1, part 0 to part 2: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.860e-5 steps)
interface 0, part 1 to part 0: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 6.540e-5 steps)
interface 2, part 1 to part 2: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 6.540e-5 steps)
interface 1, part 2 to part 0: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.680e-5 steps)
interface 2, part 2 to part 1: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.680e-5 steps)
number format of the one device compared with: f64
relative L2 difference of the final state from one device: 2.275174049648792e-2 (largest over the steps 2.3843706910999598e-2); within the tolerance 1e-5: NO
```

The last line compares the run with one device. With these values every message arrives one step late, and the difference is about 2 %. Dyne warns that the stability of such a run is not verified (`W_STABILITY_UNVERIFIED`). Converted AI models are made for the realtime mode with the same option, `--mode realtime`, at the conversion. `dyne run` then reports the difference from the same converted model in the synchronous mode. It simulates the delays and losses on one PC; the small models run as threads and use the newest message that has arrived. (Models divided by roles, `--roles-file`, or by the parts of a body, `--limbs-file`, are computed one part after another in one process.) Transformers whose tokens have places do not run in this mode yet.

### Which device has the global model

Dyne chooses the device of the global model. To choose it yourself, name it in the device map with `global_model`. `parts: false` marks a device that gets no small model; here the server has the global model and nothing else:

```yaml server.yaml
global_model: server
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [pc0, pc1, pc2, server]}
devices:
  - {id: pc0, class: cpu}
  - {id: pc1, class: cpu}
  - {id: pc2, class: cpu}
  - {id: server, class: cpu, parts: false}
```

```console
$ dyne partition heat.toml --devices server.yaml --ai-mode structure-native --data-gen seed=3,count=64 -o placed
placed: kind structure_native, 3 small models, 3 neighbour pairs, global model: on server
computes in f64, the devices' number format
weights cut out of the Jacobian: one_minus_relative_l2 = ...
part 0 on pc0: 63 places
part 1 on pc1: 63 places
part 2 on pc2: 66 places
```

`global_model: [server, pc0]` names several in order of preference: the next one is for the case that the first is lost. A device with `parts: false` that is not named there gets nothing to compute, for example a PC that only shows the state. Both settings also work for the Poisson equation, and `parts: false` for every split.

### When a device is lost

`runtime.yaml` stops the device `pc1` at step 100. The failure is simulated: `pc1` is marked as lost, but its values are not really taken away. So these runs do not show yet that recovery works when the values are really gone ([#626](https://github.com/physical-edge-native/dyne/issues/626)).

```yaml runtime.yaml
version: 1
events:
  - {step: 100, stop_device: pc1}
```

**Return to the last save:**

```console
$ dyne partition heat.toml --devices device.yaml --recovery rollback -o saved
saved: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; the state is saved every 100 steps
$ dyne run saved --runtime runtime.yaml --verify-single
2 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
self-healing: 1 switches, 1 rewrites of resource.yaml, 1501 steps computed
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

**Estimate from the neighbours.** The run goes on without computing anything again, and its result is approximate (`W_DEGRADED`):

```console
$ dyne partition heat.toml --devices device.yaml --recovery reconstruct -o estimated
estimated: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; the state of a lost part is made up from its neighbours
$ dyne run estimated --runtime runtime.yaml
2 parts ran 1500 steps; sha256 of the final values 2619f1073aa68535bb819812769cc3ac28369034171a97cd3c3e44f2e0e8847c
self-healing: 1 switches, 1 rewrites of resource.yaml, 1500 steps computed
```

**Start again** (the default):

```console
$ dyne partition heat.toml --devices device.yaml -o again
again: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run again --runtime runtime.yaml --verify-single
2 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
self-healing: 1 switches, 1 rewrites of resource.yaml, 1601 steps computed
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

**Going on without a takeover is planned.** The self-healing of converted AI models is limited: one that keeps its weights cannot go on after a loss yet.

## Microcontrollers

A device with `class: mcu` in the map gets a WebAssembly module for its part of a physics simulation: see [the guide to the `dyne` command](guide/split-with-dyne.md#6-put-a-part-on-a-microcontroller). For the Poisson equation and for models converted by training, the tool `dyne-split-boards` of the repository writes the files. All of this was checked on one PC, divided and with messages; running it on real boards is in progress.
