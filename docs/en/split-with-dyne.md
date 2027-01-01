# Guide: split a problem with the `dyne` command

This guide splits a heat problem over three computers, runs the split, checks it against one computer, and lets one of
the three fail during the run. The computers are simulated: everything runs on your PC, in a few seconds. You write two
small files and no code.

To split a model of your own that is written in Rust, see [split your own model](split-your-own-model.md).

## 1. Build the command

You need Rust and the WebAssembly target ([installation](installation.md), step 1) and a copy of this repository. In
the root of the repository:

```sh
cargo build --release -p dyne-split --bin dyne
export PATH="$PWD/target/release:$PATH"
dyne --help
```

The build takes a few minutes the first time. Without the WebAssembly target, everything on this page works except
step 6. Work in a folder of your own from here on.

## 2. Say what to compute

`heat.toml`: heat spreading in a plate of 16 x 12 points.

```toml heat.toml
[problem]
kind = "heat"
grid = [16, 12]
spacing = 0.1       # metres
dt = 0.001          # seconds
steps = 1500

[coefficients]
alpha = 0.5         # square metres per second
```

`dyne` checks that the time step is small enough for this grid. With `dt = 0.1` it stops with the error `E_UNSTABLE`
and names the condition.

## 3. Say what to compute it on

`device.yaml`, the device map: the devices at hand, and which of them are joined by which network.

```yaml device.yaml
networks:
  - {id: lan, kind: wired, devices: [desk, lab, shelf]}
devices:
  - {id: desk, class: cpu}
  - {id: lab, class: cpu}
  - {id: shelf, class: cpu}
```

A device's `class` is `cpu`, `gpu` or `mcu` (a microcontroller). Speed, memory, bandwidth and latency have default
values per class and kind of network. **They are round figures, not measurements.** State your own where the result
matters: `flops`, `memory_bytes` for a device; `bandwidth_bps`, `latency_s` for a network. `dyne` writes the complete map, with the
defaults it filled in, to `resource.yaml` in the output.

Every device gets a part. One that should not, such as a computer that only shows the state, says `parts: false`. Where a
model has a global model, `global_model: desk` at the top of the file puts it on that device; with a list,
`global_model: [desk, lab]`, the second takes over when the first is lost. A device that should hold the global model
and nothing else is named there and says `parts: false`.

**With a single device named, its loss leaves nothing to take over.** The model then runs without its global model, or,
if it cannot, the split says so. A robot's whole-body controller converted by its limbs is a case that cannot: if the
named device and then a second device are lost, no plan is left and the run stops with `E_NO_FALLBACK`. A second device
in the list avoids it.

## 4. Split it

```console
$ dyne partition heat.toml --devices device.yaml -o out
out: 3 parts, 3 interfaces, global component: none
part 0 on desk: 62 units
part 1 on lab: 70 units
part 2 on shelf: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
```

A unit is one point of the plate. An interface is where two parts meet and exchange values. The parts are not exactly
equal: up to 10 % off is allowed, to send fewer bytes. A global component is a small extra computation that some
problems need when they are split; heat does not.

The folder `out` holds:

| File | What it is |
|---|---|
| `plan.json` | the plan: which points are on which device, what is exchanged and how often, what the split guarantees, and why it was chosen (`decisions`) |
| `parts/` | one file per device |
| `resource.yaml` | the device map with all defaults |
| `graph.dcg` | which point depends on which |
| `problem.toml`, `device.yaml` | copies of your files |

If something about a split deserves attention, `dyne partition` prints a warning as one line of JSON, for example
`W_IMBALANCE` when the devices' shares are far from their speeds.

## 5. Run it, and compare with one device

```console
$ dyne run out --verify-single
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

The last line is the point: the split changes where a number is computed, not the number. The run started with a warm
block in the middle of the plate, because the problem file names no other start.

This is a run on your PC: it shows the values and the bytes sent, **not** how long real devices would take. The plan's
step time is an estimate from the figures in `resource.yaml`.

To get the values themselves, add `--stats stats.json`: `values` in that file has one number per point.

### A problem that is solved by iteration

A `poisson` problem is solved by iteration until the residual, relative to the right-hand side, is at most
`solve_tolerance` (`--set solve_tolerance=...`; by default 1e-6, and 1e-4 when all devices compute in f32). On several
devices the plan adds a coarse component that saves iterations. The split run then equals **the same iteration on one
device** bit for bit. The plain iteration on one device ends at slightly different numbers, because each of the two
stops as soon as its own residual is small enough. `dyne run --verify-single` prints that difference, and the run fails
if it is above the bound in the plan (`guarantees.equivalence.tolerance_to_plain_single_device`):

    2 x condition number x solve tolerance, with an allowance for rounding

The bound holds for every right-hand side, so it is usually far above the difference. The condition number grows with
the square of the grid's side. Where the bound would not be below 1 the plan records `null` and says why; a smaller
`solve_tolerance`, or f64, then gives a bound.

Measured: the relative L2 difference divided by `solve_tolerance`, with 4 / 16 parts, f64 at 1e-6 and f32 at 1e-4.
The point source is 1 at one point in the middle; the smooth one is half a sine wave along each axis.

| Grid | Point source, f64 | Point source, f32 | Smooth, f64 | Smooth, f32 |
|---|---|---|---|---|
| 12 x 12 | 4.23 / 4.23 | 4.21 / 4.21 | 0.48 / 0.99 | 0.49 / 0.98 |
| 20 x 20 | 6.90 / 6.90 | 6.90 / 6.90 | 0.48 / 0.99 | 0.48 / 0.99 |
| 32 x 32 | 10.93 / 10.93 | 10.95 / 10.96 | 0.47 / 1.00 | 0.46 / 0.98 |
| 64 x 64 | 21.60 / 21.60 | 21.64 / 21.66 | 0.46 / 1.00 | 0.38 / 0.76 |
| 128 x 128 | 42.89 / 42.89 | 42.95 / 43.02 | 0.46 / 1.00 | does not converge |

In the last case rounding in f32 keeps the residual above 1e-4: measured with 4 parts, it is no smaller after 30,000 rounds
than after 20,000. A solve that has not converged after its largest number of rounds is an error that says why and what to
change. That number is 10,000, or more where the grid and the tolerance ask for it: twice the rounds the plain iteration
needs. For 128 x 128 points and 1e-6 those are about 46,600, and `dyne partition` prints a note. Measured there: 46,585
rounds for the plain iteration with the smooth source, 20,070 with the coarse component on 4 parts; with the point source
33,704 and 32,294. `--set solve_max_exchanges=...` sets another limit.

In realtime mode the figure in the plan (`guarantees.equivalence.tolerance`, set with `--set tolerance=...`; by default
1e-5, and 1e-3 in f32) is a **criterion**, not a bound: a run is compared with it, and can miss it without a fault in the
split. As the table shows, a large grid may need a smaller `solve_tolerance` to meet it.

## 6. Put a part on a microcontroller

`with-board.yaml` is the same map with a microcontroller in place of the third computer:

```yaml with-board.yaml
networks:
  - {id: lan, kind: wired, devices: [desk, lab, shelf]}
devices:
  - {id: desk, class: cpu}
  - {id: lab, class: cpu}
  - {id: shelf, class: mcu, flops: 1000000000}
```

```console
$ dyne partition heat.toml --devices with-board.yaml -o board
board: 3 parts, 3 interfaces, global component: none
part 0 on desk: 99 units
part 1 on lab: 83 units
part 2 on shelf: 10 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
part 2 on shelf: parts/part-0002.wasm (... bytes), asks for 81920 bytes of memory: 65536 that it declares and 16384 for its code
```

The slower device gets fewer points, and its part is a WebAssembly module with the solver in it. The `flops` here make
the board far faster than a real one, so that it gets more than a point or two of so small a plate. Loading a module onto
a real board is not part of this guide.

## 7. Let a device fail

`runtime.yaml` says what happens during the run: at step 100 the computer `lab` stops.

```yaml runtime.yaml
version: 1
events:
  - {step: 100, stop_device: lab}
```

The plans for the loss of each device were made with the split (for up to 100 devices). A run that shall not start again
from the beginning needs more: with `--recovery rollback` every device saves its state on another one from time to time.

```console
$ dyne partition heat.toml --devices device.yaml --recovery rollback -o safe
safe: 3 parts, 3 interfaces, global component: none
part 0 on desk: 62 units
part 1 on lab: 70 units
part 2 on shelf: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; the state is saved every 100 steps
$ dyne run safe --runtime runtime.yaml --verify-single
2 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
self-healing: 1 switches, 1 rewrites of resource.yaml, 1501 steps computed
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

The two computers that are left went back to the last save, took over the points of `lab`, and finished with the same
bits as before.

## Split a neural network that does not fit on one device

`dyne partition` takes a neural network as an ONNX file and splits it in the same way:

```sh
dyne onnx-coverage model.onnx       # the operators in the model, and whether Dyne supports them
dyne partition model.onnx --devices device.yaml -o out
dyne run out --verify-single
```

This is **model parallelism**: one model is split without changing its content and run on several devices. Dyne
guarantees that the result equals the run on one device. Use it when a model is too large for one of your machines. It
is what `dyne partition` does unless you ask for something else (the option `--ai-mode exact` says it explicitly), and
it works for training too, with `--task train`.

The guarantee has limits, and `plan.json` always states the one that holds (`guarantees`):

- training with `--train-guarantee deterministic` does **not** guarantee the result of one device, only the same result
  every time the same split is run. The default, `bit_exact`, does;
- `--mode realtime`, in which no device waits for another, does not guarantee it either: a run reports how far it is off.
  The default is the synchronous mode (`--mode exact`), in which every device waits for its neighbours' values. How the
  devices run (`--mode`) and how the model is split (`--ai-mode`) are two settings;
- operators that Dyne hands to ONNX Runtime agree within a stated tolerance, not bit for bit.

`--verify-single` runs the whole model on your PC as well, so leave it out for a model that does not fit there.

`--ai-mode structure-native` is something else: it converts the model into small ones that mostly talk to their
neighbours. That changes the model and its results.

## How much is sent

`traffic` in `plan.json` has bytes per second, for every network and in total. Two sums are there to compare:

- **the traffic when divided**: `raw_sensor` + `interface` + `summary`, and `sensor_input` where the plan has it;
- **the traffic when gathered on one device (computed)**: `centralized_baseline`. No run made it: it is what would be
  sent if the fastest device did the same work alone.

| Figure | What is sent |
|---|---|
| `raw_sensor` | readings of a sensor that leave its device: 0, because the step that reads a sensor is placed on the sensor's device |
| `interface` | values between neighbouring parts |
| `summary` | summaries to the global model and corrections back |
| `sensor_input` | what a device has worked out from its own sensor's readings, sent to the device that computes the place the sensor sees |

`sensor_input` is there only if you say what the sensors see: Dyne cannot know it. In the file for `--places-file`, one
line per place and device, with the bytes per use of the model:

```text
place 7 1.5 0.5 0
reads 7 board-a 12
```

Here the sensor of `board-a` sees place 7, and the board says 12 bytes about it. If another board computes place 7, they
are counted; if `board-a` does, they are not. In a graph file (`.dcg`) the same is
`"deliveries":[{"unit":7,"device":"board-a","bytes":12}]`. **If your devices have sensors and nothing is declared, the
figure of the divided model is too low.** One device that does the work alone needs these data as well, so they are also in
`centralized_baseline`. `dyne run` takes `sensor_input` from the plan and does not measure it: a run on your PC reads the
model's inputs from a file.

The declaration also decides where a place is computed: `sensor_input` counts in the step time and in the bytes sent, like
the values between parts, so a place tends to go to the device whose sensor sees it. An equal share of the work for
every device still comes first.

## Other inputs

`dyne partition` also takes a small dense network in Dyne's own format (`.dynm`), a robot's joint tree (MJCF, plan
only) and a graph of your own (`.dcg`, plan only). Other problems than heat: `wave`, `vibration`, `lbm` (airflow),
`poisson`, `advection_upwind` and more; a wrong `kind` prints the list.

The same from Python, with the package in `python/dyne` (it starts the command built in step 1):

```python
import sys
sys.path.insert(0, "path/to/dyne/python")
import dyne

out = dyne.partition("heat.toml", "device.yaml", "out")
print(out.plan["guarantees"]["equivalence"])        # {'kind': 'bit_exact'}
print(dyne.run("out", verify_single=True))
```

## When something goes wrong

Every failure is one line of JSON with a `code`, a `message` and `details`, and nothing is written. Frequent ones:

| Code | What to do |
|---|---|
| `E_NO_DEVICE_MAP` | give `--devices device.yaml` |
| `E_BAD_INPUT` | the message names the file, the line and what was expected |
| `E_UNSTABLE` | make `dt` smaller, or `spacing` larger |
| `E_INFEASIBLE_MEMORY` | more devices, or devices with more memory; the message has both figures |
| `E_NO_FALLBACK` | the loss of the named device cannot be made up for; add a device or a network, or accept it with `--allow-no-fallback` |

---

_Written by an AI assistant (Claude Code), 2026-12-28, for issue #561. The commands and outputs above are run and
compared in `crates/dyne-split/tests/guide.rs`._
