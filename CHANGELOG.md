# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/) (0.x: interfaces may change).

## [Unreleased]

Entries for the next release are collected in [`changelog.d/`](changelog.d/README.md).

## [0.3.0] - 2027-01-02

Dyne is now a library that splits AI models and physics simulations over the devices you have. In 0.2.0 it was a
simulator and firmware for microcontrollers, shown with the digital twin of a room. New is the command `dyne`, which
takes a model or a problem and a map of the devices, makes the parts, runs them and compares the result with one
device. The digital twin moved to its own repository, [biot](https://github.com/physical-edge-native/biot).

The runtime computes on CPUs; support for GPUs and microcontrollers is in progress, and the `dyne` command was checked
only with several devices simulated on one computer. What works and what does not is on the page
[Status and limits](https://physical-edge-native.github.io/dyne/status/).

This section describes the difference from 0.2.0. Changes and repairs of features that are new here are not listed one
by one; they are in the history of the issues named.

### Added

**Splitting: the command `dyne` (crate `dyne-split`)**
- `dyne partition` splits a model or a problem for the devices in `device.yaml` and writes a directory with `plan.json`: which part is on which device, what is exchanged and how often, what is guaranteed, and why this split was chosen. The split follows the structure of the model (its coupling graph) and weighs computation, memory, bandwidth, latency, power, sensors, zones and distances (#332, #486, #561).
- `dyne run`, `dyne train`, `dyne verify`, `dyne analyze`, `dyne resource` and `dyne onnx-coverage`. `--verify-single` compares a run with one device; `dyne verify` makes the plan again and refuses a directory whose files do not belong together (#561).
- Physics simulations from a problem file: heat, waves, vibration, transport by a flow, diffusion that differs by axis, diffusion of fourth order, a field that drives another, the Poisson equation, and airflow by the lattice Boltzmann method, also with walls from a voxel file for heat, waves, vibration and airflow; in 64-bit and 32-bit floating point, heat also in fixed point (#561).
- Neural networks from ONNX files, for inference and for training with gradient descent, momentum or Adam. By default the split run has the bits of Dyne's run on one device. `--train-guarantee deterministic` sends less in training and gives the same result every time; one step may differ from one device by at most 1e-6, relative (#561, #636).
- For models larger than memory: weights read from their file piece by piece, `--weights-on-disk`, `--recompute N`, and `--parameters FILE` to train only some tensors (#561).
- Operators without an implementation of Dyne's own can be run by ONNX Runtime 1.29.0, within a stated tolerance (`--fallback`) (#561).
- Errors and warnings have a code and are one line of JSON, for example `E_INFEASIBLE_MEMORY` and `W_IMBALANCE` (#561).
- `dyne run` of a model whose operators are all Dyne's own computes every part with its own values and those it was sent. In training, `--verify-single` takes every step again in this way. Tests plant faults and require that the commands report them (#636).
- Tests whose expected values are worked out in the test itself, for the physics solvers, the gradients, the stability limits and the choice of a split; the ONNX project's tests of single operators divided over two devices (354 of 554 give the bits of one device, 110 of them only with their settings stored in the model; the others stop with an error); and every error code (#612, #613, #614, #615, #616, #648, #659, #677, #681).
- `global_model` in `device.yaml` names the device of the global model, and `parts: false` a device that gets no part (#584).
- Data from sensors: a split can be told which devices see which places, places go to those devices, and the plan counts what they send as `sensor_input`. `dyne partition` then prints two amounts of traffic to compare: when divided, and when collected on one device (#597).
- A Python package with the same commands, and export scripts for public models: ResNet-18, DistilBERT, Depth Anything 3, GraphCast, SmolVLA and π0 (`python/dyne_export`) (#561).

**More parts than devices, and several computers**
- `dyne partition --parts auto|N`: a device computes several parts one after another, and several devices share the work, for inference with ONNX models and for heat, waves, vibration and airflow. The estimated time is printed before the run; `--time-limit SECONDS` refuses a plan that takes longer, and `dyne measure` finds the two speeds the estimate needs (#570, #571).
- `--save DIR` and `--resume DIR`: a run in turns or a training goes on after the process was stopped, with the bits of a run that was never interrupted (#572).
- `dyne node` and `dyne run DIR --on computers.txt`: a split made with `--parts` runs on several computers over TCP. Nothing is encrypted. Tried with several processes on one computer, not yet on two real ones (#625).

**Conversion into a Structure-Native Model (small models that talk to their neighbours, and one global model)**
- `dyne partition --ai-mode structure-native`, with the weights of the model kept (`--convert-mode inherit`: graph networks, Transformers whose tokens have places, vision-language-action models divided by roles), by training (`--convert-mode train`, also a robot's controller divided by parts of the body), or from physics solvers with a balancing global model (`--convert-mode solvers`). The result is an approximation unless the plan says otherwise (#561, #603, #606).
- `dyne sn-diagnose` measures before a conversion what a model's outputs depend on (#561).
- `dyne replace` puts a physics solver in place of a small model (#561, #606).

**Late values and lost devices**
- `--mode realtime`: no device waits for a late value, and a run reports how far it is from one device. For heat conduction and transport by a constant flow, late or lost values cannot make the result grow without bound; for other problems the plan says that the stability is not verified (#561, #590, #642, #669).
- Plans for the loss of every device, made with the split for up to 100 devices. `dyne run --runtime` goes on after the loss and return of devices: from the start, from saved states (`--recovery rollback`), with values estimated from the neighbours (`--recovery reconstruct`), or without the lost part (`--on-loss go_on`). This is for heat, waves, vibration, airflow, transport by a flow, the Poisson equation and neural networks. In such a run a stopped device takes its values with it, and a lost message is sent again (#561, #621, #626, #629, #663).
- `heartbeats: messages` in `runtime.yaml` counts every message as a sign of life, so that a loss is noticed sooner (#643).
- `--record` and `dyne replay` repeat such a run; in the synchronous mode a message missing in the record shows. Records from development versions before this release are refused unless `--old-record` is given (#561, #672).

**Microcontrollers**
- `dyne partition` writes a WebAssembly module for each microcontroller, for most of the physics simulations (heat, waves and vibration also around solid cells, heat with a coefficient per place, airflow in two and three dimensions) and for models converted by training, and counts the memory it needs. The firmware `node-esp32` runs these files; checked on a PC with simulated boards and the firmware's own C code, not yet on boards (#561, #573, #574, #575, #628, #640, #675, #680).
- New solvers: `split-actor` (a part of a split), `face-actor` (solid cells and coefficients per place), `lbm-actor` and `flow3d-actor` (airflow), `sn-actor` (a small model), `motion-actor` (predicts moving objects), `vib-actor` (a vibration field that locates taps) (#202, #340, #539, #561, #574, #666, #675).
- `node-esp32`: up to nine links per board instead of four, steps by the synchronised clock without waiting, new input at every use, devices that leave and rejoin a 2D run, and a log of a cooperative run kept in memory (#143, #167, #594, #608, #656).
- `scripts/hwday_parts.py`, `scripts/hwday_split.py`, `scripts/hwday_airflow.py` and `scripts/hwday_energy.py` carry out the planned measurements on boards with one command each (#467, #551, #581).
- `pps-recorder`: firmware that records the devices' clock pulses with a spare ESP32 (#154).

**GPUs (not run on a GPU yet)**
- `crates/dyne-gpu` computes the parts of a model with ONNX Runtime, and those of heat, waves and vibration with a CUDA kernel. Its command is `dyne-gpu run`; the command `dyne` does not use it (#569, #585, #600).

**The library behind it, and earlier tools**
- Problem graphs, partitioners, a cost model, and executors with threads, with a simulated network and with simulated boards, for models of your own in Rust; the guide is `docs/en/split-your-own-model.md` (#332, #381, #383, #397, #413).
- `dyne-split-plan`, `dyne-split-run`, `dyne-split-compare` and `dyne-split-boards`: boards' configurations, a checked split of a small network, a comparison of partitioners, and the boards' files and checksums (#340, #355, #531, #573).
- `dyne-native`: a room's airflow in three dimensions, in memory or on disk, resumable, with the same bits for every division, and 2D heat with walls (#486, #487).
- `dyne-sim`: another solver on chosen devices (`--wasm-node`) and runs of points of uneven size (`--weights`) (#197, #350).
- `dyne-sim2d`: devices that leave and rejoin (`--leave`, `--rejoin`, `--fail`, `--return`), sources (`--source`), fields as NumPy files (`--field-every`), blocks of uneven size (`--weights-x`, `--weights-y`) and the instructions per step in `--perf-log` (#142, #317, #318, #350, #375).
- `.dynm` files (still version 1) and `scripts/onnx_import.py`: ELU, LeakyReLU, a clip of the output, and constant normalisation of the inputs (#201).
- `bench-c5`: percentiles of the inference time, networks of the size of a walking policy, builds for the ESP32-S3, and tools that count instructions and replay recordings on a PC (#156, #299).
- Error bounds for chains of classical and learned solvers and for the 2D wave equation, and measured stability limits of such chains, in `theory/guarantee` (#197, #329, #520, #526).

**Documentation**
- The documentation site says what Dyne is now, in English and with its main pages in Japanese: Install, Quickstart, Modes with a command for every path, Autonomous sites, Structure-Native Model, Status and limits. Tests run the commands. The README is new and has a Japanese version (#478, #578).
- A guide to the command `dyne` (`docs/en/split-with-dyne.md`) whose commands a test runs (#561).
- The conditions for equal bits, each with the check behind it (`docs/2026-12-12-bit-exact-conditions.md`) (#365, #403).
- Records of the public models: which were split, and which were computed again with separate values for each part (`docs/2027-01-02-public-models-with-separate-parts.md`) (#561, #636).

### Changed
- `dyne-sim` and `dyne-sim2d` report a run whose values became NaN or infinite as `DIVERGED` (exit code 2) instead of a difference in bits (#76).
- `dyne-native`, `dyne-sim` and `dyne-sim2d` take their division from `dyne-split` (#350).
- `mlp-core` and the solvers built on it need about a third of the instructions per inference, with the same bits (#297).
- The heat (1D) and wave (2D) solvers copy only the part of their arrays that is in use, with the same bits; a 2D wave step on a 32 x 32 block takes about a ninth of the instructions (#377).
- CI builds the ESP32 firmware when it changes, and a new commit of a pull request stops the run of the commit before it (#347, #598).

### Removed
- The digital twin of a room moved to [biot](https://github.com/physical-edge-native/biot): the solver `sdf2d-grid-actor`, the scenes, simulated distance sensors, scoring and placement of `dyne-sim2d` (`--scene` stops with a pointer to biot), the OpenFOAM export of `dyne-export` with `dyne-foam`, the room scripts, `vl53-eval` and the records of the room. `dyne-export` keeps the VTK export (#331).

### Fixed
- `dyne-wire`, the firmware's decoder and the `.dynm` loader return an error for malformed input instead of reading past a length or wrapping a count (#230).
- Firmware: the status of the range sensor and the checksum of a one-dimensional run with more than 1024 points could be written past their buffers (#594).
- `scripts/wave2d_cluster.py run` refuses a layout whose blocks are too large for the boards' solver before it starts anything.
- Building the solver for boards no longer changes files that git tracks (#287).

## [0.2.0] - 2026-11-27

Room twin on real hardware (2026-11-21), English documentation site, native PC solvers moved in from barye,
export to OpenFOAM, VTK and USD, and checks of learned solvers and cooperative-run logs without hardware.
The tag `v0.2.0` points to 2919654, which also contains #199 (listed below under Added).

### Added
- `scripts/first_flash.py`: first USB flash of many ESP32 boards in a row, with boot-log checks and a MAC/node-id CSV (#1).
- `dyne-sim2d --replay` / `--replay-record` and `scripts/hw_replay.py`: replay the sensor input that hardware nodes fed to their actors and check the nodes' state hashes bit for bit; the firmware publishes these records (QoS 1) when the run configuration sets `"replay":{"log":true}` (#2).
- `scripts/wave2d_cluster.py`: run the 2D wave equation on a node cluster (configure, start, collect per-node hashes, compare bit for bit with dyne-sim2d), with fake nodes and a standard-library MQTT broker so CI rehearses the whole flow without hardware (#4).
- `docs/en/hardware.md`: English hardware guide (firmware build, flashing many boards, clock synchronisation, over-the-air updates, a 2D cluster run checked against the simulator, replay of recorded input) (#7).
- `docs/en/`: English installation guide and a tutorial that writes a new solver (`examples/decay1d-actor`) and checks it bit for bit in the simulator; CI runs the tutorial (#7).
- `node-esp32`: the node id can be stored in NVS with the MQTT control command `node_id` (targeted by MAC address, applied at the next boot), so one firmware image fits every board; the online status reports the id source (`config`, `nvs` or `mac`) (#19).
- Design record for moving the native PC patch solvers from the barye repository into Dyne (`docs/design/2026-11-16-native-backend-from-barye.md`) (#34).
- `crates/dyne-native`: native patch-solver crate (block decomposition of a grid of any dimension, one thread per patch exchanging border messages in wire format v2, field CRC-32), moved from the barye repository (#36).
- `dyne-native-wave2d`: native 2D wave patch solver on PC threads, bit-exact across splits and with `crates/wave2d-actor`, with wider borders (k layers exchanged once every k steps) and CI checks; moved from the barye repository (#38).
- `crates/dyne-native`: CI compares the native 2D wave solver with `crates/wave2d-actor` bit for bit (fields) and byte for byte (border messages); `wave2d-actor` is now built before the unit tests, independent of Python (#40).
- `dyne-native-wave3d`: native 3D wave patch solver (seven-point Laplacian, documented order of floating-point operations), bit-exact across splits and border widths, with CI checks; moved from the barye repository (#41).
- `scripts/wave2d_cluster.py run`: report the per-step exchange wait of each node (step time minus compute time, from the `rt` reports) and save it in `result.csv` / `result.json`; the runbook records node-to-PC round-trip and one-way delays (#42).
- `dyne-native-wave2d convergence` and `dyne-native-wave3d convergence`: convergence order of the native wave solvers against analytic standing waves (observed orders must lie in [1.9, 2.1]), checked once in CI by the unit tests; moved from the barye repository (#43).
- `dyne-foam` (crates/dyne-export): write a 2D or 3D field as an OpenFOAM case for `scalarTransportFoam` (one cell per grid point, lossless decimal values, face conditions, given velocity and diffusivity), read the case back bit for bit, and import a velocity field computed by OpenFOAM onto Dyne's grid (part 2 of #57: OpenFOAM export and import) (#57).
- `crates/dyne-export` and `--vti PATH` on `dyne-native-wave2d check`, `dyne-native-wave3d check` and `dyne-sim2d`: write the final 2D or 3D field as VTK ImageData (`.vti`, lossless raw Float64) for ParaView or PyVista; `dyne-vti info` reads it back and CI checks the round trip bit for bit (part 1 of #57: VTK export; OpenFOAM export and import follow) (#57).
- Design record and README note on fluids: flow given from outside for now (imported from OpenFOAM), transported quantities assimilated on the devices; flow on devices under study (#61).
- `dyne-foam case --shape SHAPE` (crates/dyne-export): leave out the cells inside the walls and furniture of the room shape that the devices build (a `.vti` of `dyne-sim2d` or the `shape.csv` of `scripts/twin_live.py`); the mesh is written as `constant/polyMesh` with the patch `walls`, checked without OpenFOAM in CI and with OpenFOAM's `checkMesh` and `scalarTransportFoam` by hand (#91).
- `dyne-foam case --sensors READINGS.csv` (crates/dyne-export): the initial temperature of an OpenFOAM case from a few point sensors (e.g. the DHT20 / BME280 of the devices), spread over the grid by inverse-distance weighting, which stays within the range of the readings; with `--shape`, also in a room with walls (#92).
- `scripts/isaaclab_go2_room.py`: load the exported room USD into Isaac Lab as static collision geometry and walk a Unitree Go2 (trained velocity-tracking policy plus a simple go-to-goal rule) through goal points; `--check-only` checks the USD and picks reachable start and goal points without Isaac (Isaac part not yet run on a GPU) (#93).
- Capture procedure for hardware runs: what to photograph and screen-record (real room next to its twin from the same viewpoint, one node leaving and rejoining), file names, where to store material per site, and a privacy check before anything is published (#94).
- Room tutorial without hardware (`docs/en/tutorial-room.md`, `scripts/tutorial_room.ps1` / `.sh`, CI step 19): simulated devices compute the shape and the temperature of a dummy room, then USD with colliders, a 3D dashboard and an OpenFOAM case are written; `dyne-sim2d --temp-sensors` nudges the 2D heat model (`heat2d-actor`: new `dyne_observe`, `dyne_set`) towards point readings, still bit-exact across splits; the tutorial checks the field by leaving each thermometer out, and documents that the heat model without heat sources fails that check (#96).
- English user documentation site (MkDocs Material) published to GitHub Pages at https://physical-edge-native.github.io/dyne/.
- Docs site: wave-equation tutorial with the 2026-11-21 hardware results.
- Docs site: include the English guides from docs/en/ at build time and add pages on how Dyne works, verification, connections to other tools, stability theory, status and limits, and components.
- Publish the 2026-11-21 IMU hardware record (7 devices on one board) under measured/ with an English report on the docs site.
- Discussion category forms for Ideas, Q&A and Show and tell (#134).
- README and documentation site: links to GitHub Discussions for questions and ideas, and to Issues for bugs (#136).
- `scripts/ci-check.sh` now checks the learned-solver path (ONNX → `.dynm` → `mlp-actor`) on Linux, macOS and Windows, including a ReLU-only network that must match the reference bit for bit with pinned CRC-32 values (#155).
- `dyne-sim2d --growth-csv` and `--snapshot-every` record how the room twin grows step by step; `scripts/twin_growth.py` draws it, and a docs-site page shows it (#157).
- `scripts/imu_record_replay.py` replays the 2026-11-21 IMU hardware record through the IMU fusion solver in the simulator (bit-exact against its reference model), and the documentation now states that fusion has not yet run on the devices (#158).
- Theory: proven error bound for classical and learned regions mixed when training leaves a residual (initial error plus the sum of one-step defects), checked in `scripts/ci-check.sh` on synthetic defects and on the learned solver in the simulator (#159).
- `dyne-sim2d --perf-log` writes a cooperative-run log (per message and per step times and bytes), and `scripts/coop_perf.py` reports latency and jitter distributions, throughput and steps per second from it (#167).
- `CONTRIBUTING.md` has a "Your first contribution" section: where to find good first issues and help-wanted issues, how to run the checks, how to hide private details in hardware records, and where to ask (#176).
- `theory/guarantee/heat_nd.py` and step 23 of `scripts/ci-check.sh`: the error bound for learned regions that leave a residual is extended to the explicit heat scheme in 2D (`r ≤ 1/4`) and 3D (`r ≤ 1/6`), proven on the theory page and checked on synthetic defects (#197).

### Changed
- Live twin exporter runs in-process and caches static parts: per-export time 3.3–3.5 s → about 0.5 s (#3).
- `scripts/build-actor-wasm.ps1` also builds `imu-fusion-actor` and lists every actor output (#5).
- English API documentation (`cargo doc`) for `dyne-wire` and `dyne-core`, no documentation warnings in the core crates (checked in CI, step 16), and `docs/en/reference.md` on the solver interface and message format (#7).
- README: a section on the native PC solvers (`crates/dyne-native`) and their role as reference and fast backend; `docs/design/` gains the superseded positioning record moved from the barye repository (#44).
- README describes the revised picture (assimilated model state on the devices, forecasting by handing the state to a PC with identical bits), the limits stated up front and related work (#52).
- README has a section on connecting to other tools: USD (Isaac Sim / Isaac Lab), VTK image data and OpenFOAM cases (#58).
- `README.md` restructured around the core workflow (write a solver, check it in the simulator with faults, deploy to ESP32 devices, check hardware against the simulator, use or export the result); states when results are the same bits across platforms; related work extended; `docs/design/2026-11-17-state-of-the-field.md` lists comparison targets (#68).
- `heat2d-actor`: a step copies only the block's own points instead of swapping the two whole state arrays, about 30 times faster in `dyne-sim2d` for small blocks; results are unchanged bit for bit (#96).
- README: what Dyne is for comes first (a room digital twin kept up to date by small devices, robot training in it, fields kept in step with sensors), with a picture from the room tutorial and the status of each field; the technical summary follows (#97).
- Show the 2026-11-21 real-room hardware run at the top of the README (photos, twin, Go2 in Isaac Sim) and compare simulator and hardware accuracy honestly.
- Run the room-shape OpenFOAM export on the real room of the 2026-11-21 hardware run with OpenFOAM.com v2606 and show the result in the README and docs.
- Capture procedure: media from site A may now be published after the same pre-publication check as site B.
- README: update the status after the 2026-11-21 hardware run and link the documentation and architecture sites.
- The ESP32 benchmark firmware (`bench-c5`) uses the current small `mlp-actor`, and the values the boards must report are pinned in `bench-c5/expected.txt` and checked in CI (#156).

### Fixed
- Firmware: `range` and `range_fed` MQTT messages no longer share one JSON buffer (#8).
- The 12-scenario 1D regression (`scripts/check-baseline12.sh`, now also run by `scripts/ci-check.sh`) compares against stored hashes instead of rebuilding a commit that is no longer in the public history (#25).
- `dyne-sim2d`: runs with a 2×2 or larger partition and heavy packet loss no longer hang. A node now answers a repeated message for its current step with its own copy, so nodes waiting on each other in a ring recover; a run that still makes no progress stops with a `STALL` message and exit code 2 (#26).
- `node-esp32` (wire v2 path): a 2×2 or larger grid of nodes can no longer deadlock when losses coincide. A node now answers a repeated message for its current step with its own copy, at most once per resend interval per interface (the same rule as `dyne-sim2d`), and a step that waits longer than `mode.stall_ms` (default 10 s) is reported in the node's status with the missing interfaces and counters (#29).
- node-esp32: WebAssembly linear memory is placed in PSRAM on boards that have it, leaving enough internal RAM for actor and firmware OTA on ESP32-DevKitC-VE (#82).
- scripts/imu_analyze.py reads the sample rate from the record, removes per-device zero offsets before the static statistics, finds the device that worsens an axis, estimates tilt independently of mounting yaw, and no longer stops on an empty imu_fused.csv; CI checks it on a 12.5 Hz synthetic record.
- Documentation site, Status and limits: the 2026-11-21 power-loss row now says the device reconnects but does not yet rejoin the computation on hardware (#131).
- README: the 2026-11-21 power-loss row now says the device reconnects but does not yet rejoin the computation on hardware (#131).
- `dyne-sim` and `dyne-sim2d`: `--steps 0` no longer runs one step on the split nodes, so the run keeps the initial field and matches the single-node reference (#138).
- `docs-site/concepts.md` no longer says that a device that lost power rejoins the computation; it reconnects but does not yet rejoin (#145).
- Firmware comment examples use a locally administered MAC address (`02:00:00:…`) instead of one with a real vendor prefix (#146).

## [0.1.0] - 2026-11-15

First public release. Development history since 2026-08 is included.

### Added
- WebAssembly solvers for the 1D/2D heat equation and a learned 1D solver
  (time-discrete physics-informed neural network).
- Deterministic N-device simulators (1D, 2D) with injected packet loss, delay,
  pauses and partitions; split solutions are bit-exact with single-device solutions.
- Adding, removing and handing over devices at runtime.
- ESP32 firmware running the same WebAssembly solvers over Wi-Fi with
  configuration and monitoring over MQTT, and on-device data assimilation.
- Room-shape reconstruction from range sensors (simulator stage).
- Cross-platform regression script (`scripts/ci-check.sh`) and CI.

### Changed
- Wi-Fi scan logs in `measured/` have MAC addresses replaced by pseudonyms
  (consistent within the data set) before publication.
