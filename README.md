# Dyne

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24241009.svg)](https://doi.org/10.5281/zenodo.24241009)

English | [日本語](README.ja.md)

Dyne is a Rust library that provides the following:

- It takes a training or inference task of a Physical AI model, or a physics simulation, that needs a GPU, together with a map of the devices you have, and splits it into models or subdomain solvers (one solver per subdomain, as in the domain decomposition method, DDM) that run in parallel, or one after another from a queue, on **cheaper GPUs**.
- It takes a training or inference task of a Physical AI model, or a physics simulation, that needs a GPU, together with a map of the devices you have, and splits it into models or subdomain solvers that run in parallel, or one after another from a queue, on **CPUs**.
- It takes a training or inference task of a Physical AI model, or a physics simulation, that needs a CPU, together with a map of the devices you have, and splits it into models or subdomain solvers that run in parallel, or one after another from a queue *(planned)*, on **microcontrollers**.
- It provides the runtime for GPUs *(in progress)*, CPUs and microcontrollers *(in progress)* that runs these models and subdomain solvers.

What works today and what does not is listed under [Status](#status).

## Which user are you?

1. **You want to train, run or compute, on the devices you have, a Physical AI model or a physics simulation that asks for an expensive GPU, and you want exact results:** see the [Quickstart](https://physical-edge-native.github.io/dyne/quickstart/) tab of the documentation.
2. **You want to split a Physical AI model into pieces small enough for the CPUs, microcontrollers and existing IoT devices on site, losing as little performance as possible; or you want to bring a Physical AI robot into the room you live in or the place you work in, and in the end have the site run autonomously:** see the [Autonomous sites](https://physical-edge-native.github.io/dyne/autonomous-sites/) tab. This is the core of the project's development now, and it is still on the way. The tab explains the Physical-Edge Native Architecture, which we propose for bringing Physical AI on site and running the site autonomously at the lowest possible cost, and the Physical AI model architecture that goes with it ([Structure-Native Model](https://physical-edge-native.github.io/dyne/structure-native-model/)), and says clearly which stage we have reached.

## Install

You need [Rust](https://rustup.rs/) (stable) and Git. Linux, macOS and Windows work.

```sh
rustup target add wasm32-unknown-unknown   # only for parts that go to microcontrollers
git clone https://github.com/physical-edge-native/dyne.git
cd dyne
cargo install --path crates/dyne-split --bin dyne
```

The build takes a few minutes. It installs one command, `dyne`. More: the [Install](https://physical-edge-native.github.io/dyne/install/) tab.

## A short example

Split a heat simulation over three computers, and check the result against one computer. The three computers are simulated on your PC, so you need nothing else. Write two small files.

`heat.toml`, what to compute: heat spreading in a plate of 16 x 12 points.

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

`device.yaml`, the map of the devices you have. What you leave out (speed, memory, bandwidth) is filled in with default values, which are round figures and not measurements.

```yaml device.yaml
networks:
  - {id: lan, kind: wired, devices: [desk, lab, shelf]}
devices:
  - {id: desk, class: cpu}
  - {id: lab, class: cpu}
  - {id: shelf, class: cpu}
```

Split it, and run it:

```console
$ dyne partition heat.toml --devices device.yaml -o out
out: 3 parts, 3 interfaces, global component: none
part 0 on desk: 62 units
part 1 on lab: 70 units
part 2 on shelf: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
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

The last line says that the split run gave the same bits as one device. The run shows the values and the bytes sent, not how long real devices would take.

`dyne partition model.onnx --devices device.yaml -o out` splits a neural network in the same way, for inference, or for training with `--task train`.

## Status

Research prototype (v0.x): interfaces change without notice. Splitting for a map of GPUs, CPUs or microcontrollers works, and the CPU runtime works. **Not there yet:**

- **GPU runtime: in progress.** A model or a simulation can be split for GPUs; the parts cannot be computed on a GPU yet.
- **Microcontroller runtime: in progress.** Earlier solvers of this repository ran on ESP32 boards, split over up to 16 of them with the same bits as on a PC. The parts that the `dyne` command writes have not run on a board yet, and neither has a small model of a Structure-Native Model.
- **Several computers: tried on one computer only.** `dyne run --on` runs the parts on several computers, for inference and some physics simulations. It was tested with several processes on one PC, not yet on two real computers. How far the parts are kept apart in the other runs is on the [Status and limits](https://physical-edge-native.github.io/dyne/status/#what-a-run-on-one-pc-shows) tab.
- **More parts than devices (running parts from a queue), alone or combined with running in parallel: not yet for training or on microcontrollers.** With `--parts` it works on CPUs for inference with ONNX models and for heat, waves, vibration and airflow.
- **Numerical stability is guaranteed only within limits.** For physics simulations with a known condition on the time step, in the synchronous mode, `dyne` checks the condition before the run and refuses a step that breaks it. In the realtime mode, in which no device waits for late values, stability is not guaranteed in general. The plan of every split states what holds for it.

Details: the [Status and limits](https://physical-edge-native.github.io/dyne/status/) tab. We do not claim that running split over many devices is better than a central computer or a GPU.

## Documentation

The documentation is at <https://physical-edge-native.github.io/dyne/>, in English and Japanese. The [Modes](https://physical-edge-native.github.io/dyne/modes/) tab has a command for every way to use Dyne. Some of the guides, in the repository:

- [Guide to the `dyne` command](docs/en/split-with-dyne.md): splitting a problem in two small files, a part for a microcontroller, a device that fails during the run, neural networks, error messages
- [Guide: split your own model](docs/en/split-your-own-model.md) written in Rust
- [Tutorial: write your own solver](docs/en/tutorial.md)
- [Hardware guide](docs/en/hardware.md) for ESP32 boards, with the earlier solvers

Questions and ideas: [GitHub Discussions](https://github.com/physical-edge-native/dyne/discussions).

**Looking for the digital twin of a room?** Building the shape of a room from distance sensors, one of the uses of Dyne, moved to its own repository, [biot](https://github.com/physical-edge-native/biot).

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
Please ask questions and share ideas in [GitHub Discussions](https://github.com/physical-edge-native/dyne/discussions); report bugs as [Issues](https://github.com/physical-edge-native/dyne/issues).
`bash scripts/ci-check.sh` runs the whole regression suite without hardware, as CI does on Linux, macOS and Windows.

## How this software is developed

What is built, and why, is decided by the author. Much of the implementation is written by AI coding assistants (Anthropic Claude). Every change is checked by the regression tests in CI before it is merged.

## Articles and talks

- 2026-12-05, Japanese: [分散・エッジ環境で物理モデルを並列実行するライブラリDyneの紹介](https://qiita.com/gunjou-like/items/ae5adaf86567974e9847) ("Introducing Dyne, a library for running physical models in parallel on distributed edge devices"), by gunjou-like on Qiita

## Citing

See [CITATION.cff](CITATION.cff).

## Acknowledgements

This work is supported by the IPA MITOU IT program (FY2026).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work
by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
