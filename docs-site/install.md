# Install

Linux, macOS and Windows work. You need [Rust](https://rustup.rs/) (stable) and Git.

```sh
rustup target add wasm32-unknown-unknown   # only for parts that go to microcontrollers
git clone https://github.com/physical-edge-native/dyne.git
cd dyne
cargo install --path crates/dyne-split --bin dyne
```

The build takes a few minutes. Cargo puts the command `dyne` into its own folder (`~/.cargo/bin`), which rustup adds to your `PATH`. Check it:

```sh
dyne --help
```

If you add the WebAssembly target later, run the last line of the first block again with `--force`: the solver for microcontrollers is built into the command.

## What else you may need

| For | You need |
|---|---|
| splitting a model from PyTorch or another framework | the model as an ONNX file. Exporting and checking it takes Python with `numpy`, `onnx` and `onnxruntime` |
| operators Dyne has no implementation of | build with `--features onnxruntime`, and Python with `onnx` and `onnxruntime`: those operators are then run by ONNX Runtime |
| using Dyne from Python | the package in `python/dyne` of the repository; it starts the `dyne` command |
| writing solvers, the simulators, the regression suite, ESP32 boards | the [full installation guide](guide/installation.md) |

There is no package on crates.io or PyPI yet. Next: the [Quickstart](quickstart.md).
