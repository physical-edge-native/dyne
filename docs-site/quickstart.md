# Quickstart

Read this page and [Modes](modes.md) if this is your problem: "I want to train, run or compute, on the devices I have, a Physical AI model or a physics simulation that asks for an expensive GPU, and I want exact results."

First install Dyne as the [Install](install.md) page says.

## What Dyne does

Dyne is a Rust library that provides the following:

- It takes a training or inference task of a Physical AI model, or a physics simulation, that needs a GPU, together with a map of the devices you have, and splits it into models or subdomain solvers (one solver per subdomain, as in the domain decomposition method, DDM) that run in parallel, or one after another from a queue, on cheaper GPUs.
- It does the same for a task that needs a GPU and devices that are CPUs.
- It does the same for a task that needs a CPU and devices that are microcontrollers (running parts from a queue there is *planned*).
- It provides the runtime for GPUs *(in progress)*, CPUs and microcontrollers *(in progress)* that runs these models and subdomain solvers.

It has these features:

- **Parallel, queued, or both.** The models and subdomain solvers that Dyne makes can be trained and run in parallel on several GPUs, CPUs or microcontrollers. They can also be put into the queue of one device and computed one after another, and the two can be combined: for example, a model split into 12 parts, three parts on each of 4 GPUs, each GPU computing its three in turn. *(With `--parts`, for inference and for heat, waves, vibration and airflow. For training and on microcontrollers this is planned: there every device has one part.)*
- **A device map.** Dyne reads the devices you have from `device.yaml`, a file that you write, fills in what you left out with default values, and writes the complete map to `resource.yaml`, which the split is based on. The map holds: the wired and wireless networks, the devices on each, and each network's bandwidth and signal strength; for each device its computing speed, its memory, its rough position and the kinds of sensor it can read.
- **Self-healing.** While a split runs, things can change: a device fails, or devices move far. Dyne then updates `resource.yaml` and makes the split fit it again. You can also edit `device.yaml` during a run; Dyne reads it again at a fixed interval (1 second unless you set another).
- **Numerical stability, within limits.** What Dyne guarantees about the stability of a run, and what it does not, is on the page [Status and limits](status.md#numerical-stability).

## An example: a robot model that needs more than 70 GB

You want to fine-tune π0 on data of your own robot, but you cannot buy a GPU with more than 70 GB of memory. (More than 70 GB is what the [authors of π0 state](https://github.com/Physical-Intelligence/openpi#requirements) for full fine-tuning.) Dyne splits the model to fit the devices you have, for training or for inference.

!!! warning "Where this stands today"
    Dyne splits such a model for the maps below. The parts then run **on the CPU of one PC, which simulates the devices**: computing on GPUs is in progress, and running on several computers has been tried on one computer only. π0 was split over six simulated devices of 8 GB in this way, for inference and for one training step; that run counted what each device would hold and send, and the parts did not yet compute with separate memories ([what a run shows](status.md#what-a-run-on-one-pc-shows)). That is a check of the split, not yet a way to fine-tune π0 in practice: it is slow ([Status and limits](status.md#speed)).

### Step 1: write down your devices

Write a file `device.yaml`. Here are four examples; the names of the files differ so that you can try all of them.

**1. Six GPUs with 8 GB each.** (Few people have six. As the work goes on, two or three will be enough.)

```yaml six-gpus.yaml
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [gpu0, gpu1, gpu2, gpu3, gpu4, gpu5]}
devices:
  - {id: gpu0, class: gpu, memory_bytes: 8589934592}
  - {id: gpu1, class: gpu, memory_bytes: 8589934592}
  - {id: gpu2, class: gpu, memory_bytes: 8589934592}
  - {id: gpu3, class: gpu, memory_bytes: 8589934592}
  - {id: gpu4, class: gpu, memory_bytes: 8589934592}
  - {id: gpu5, class: gpu, memory_bytes: 8589934592}
```

**2. A few PCs with only a CPU**, here three with 16 GB each.

```yaml cpus.yaml
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [pc0, pc1, pc2]}
devices:
  - {id: pc0, class: cpu, memory_bytes: 17179869184}
  - {id: pc1, class: cpu, memory_bytes: 17179869184}
  - {id: pc2, class: cpu, memory_bytes: 17179869184}
```

**3. One GPU with 8 GB.**

```yaml one-gpu.yaml
devices:
  - {id: gpu0, class: gpu, memory_bytes: 8589934592}
```

**4. One PC with only a CPU.**

```yaml one-cpu.yaml
devices:
  - {id: pc0, class: cpu, memory_bytes: 17179869184}
```

With one device (3 and 4), a model that fits into its memory is not split and runs as it is. A model that does not fit stops with the error `E_INFEASIBLE_MEMORY` and both figures; for inference, `--parts auto` then computes it [part by part](modes.md#more-parts-than-devices); for training that is planned.

`memory_bytes` is in bytes (8589934592 is 8 GiB). Devices on one network can talk to each other. What you leave out gets a default value; **the defaults are round figures, not measurements**, so state `flops` (operations per second) and `bandwidth_bps` (bits per second) where the speed matters to you.

### Step 2: split the model

π0 has about 3.3 billion parameters, so try the commands with a small one first. This repository has a network the size of a robot's walking policy, with random weights. Copy it to the folder where your maps are:

```sh
cp path/to/dyne/crates/split-actor/models/test-67-48-48-8.dynm policy.dynm
```

For inference on the six GPUs:

```console
$ dyne partition policy.dynm --devices six-gpus.yaml -o inference
inference: 6 parts, 15 interfaces, global component: none
part 0 on gpu0: 36 units
part 1 on gpu1: 20 units
part 2 on gpu2: 36 units
part 3 on gpu3: 36 units
part 4 on gpu4: 21 units
part 5 on gpu5: 22 units
fallback plans for the loss of a device: 6 of 6, in fallback/; one inference leaves no state to save for the next
```

For training on the three PCs:

```console
$ dyne partition policy.dynm --devices cpus.yaml --task train -o training
training: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 100 units
part 1 on pc1: 34 units
part 2 on pc2: 37 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
```

Your own model goes in the same way as an ONNX file, `model.onnx` in place of `policy.dynm`. `dyne onnx-coverage model.onnx` lists its operators and says which of them Dyne supports. Lines that start with `{"code":"W_...` are warnings; the split is made all the same.

### Step 3: run it

`dyne run` runs the parts with Dyne's runtime. `--verify-single` also computes the whole model on one device and compares the two; leave it out for a model that does not fit on your PC.

```console
$ dyne run training --steps 3 --verify-single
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

The last line says that training on three devices gave the same bits as training on one. In this run every device keeps its own values and gets the others only as messages; the parameters are updated in one place. [What a run shows](status.md#what-a-run-on-one-pc-shows) says how this is for other models. The inputs and targets here are drawn from a seed. Your own inputs for inference go into a folder that you name with `--inputs`.

A physics simulation is split and run with the same two commands. Its input is a small text file instead of a model; the [guide to the `dyne` command](guide/split-with-dyne.md) goes through an example.

## Choose your mode

Follow the chart. Running parts one after another is for inference and physics simulations; for training it is planned. The commands for every path are on the page [Modes](modes.md#user-1).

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
    Q3 -->|"One"| P2["Run one after another"]
    Q3 -->|"Several, but<br>too little memory"| P3["Parallel and one<br>after another"]

    P1 --> R["Synchronous mode"]
    P2 --> R
    P3 --> R
```
