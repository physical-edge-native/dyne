# Connecting to other tools

Dyne does not try to replace established simulators: it hands its fields to the tools you already use, and takes trained
networks from PyTorch.

| Target | What is exported | Use | Status |
|---|---|---|---|
| VTK image data (ParaView, PyVista) | 2D/3D field state, stored losslessly | inspection and post-processing | implemented (`--vti PATH`), read-back checked bit for bit in CI |
| Trained networks from PyTorch (ONNX, import) | small fully connected networks, converted to a weight file the devices load | robot policies and learned solvers on the devices | implemented for the operations listed [below](#trained-networks-from-pytorch-onnx) |

To split a trained network over several devices, give its ONNX file to the `dyne` command instead: see the
[Quickstart](quickstart.md). The exports of a room's shape (USD, MJCF, OpenFOAM) moved to
[biot](https://github.com/physical-edge-native/biot).

## ParaView (VTK)

```sh
# write the final field of a run as VTK image data, then print each array's CRC-32
cargo run --release -p dyne-native --bin dyne-native-wave2d -- check --grid 41x41 --steps 400 --splits 1x1,2x2 --vti wave2d.vti
cargo run --release -p dyne-export --bin dyne-vti -- info wave2d.vti
```

Values are stored as raw little-endian 64-bit floats, so the file reads back bit for bit. `dyne-sim2d --vti PATH`
writes the field of a split simulator run the same way.

## Trained networks from PyTorch (ONNX)

`scripts/onnx_import.py` converts an ONNX file (for example from `torch.onnx.export`) into the `.dynm` weight file
that the network solver `crates/mlp-actor` loads on a device, so the device needs no ONNX runtime.

```sh
pip install numpy onnx
python scripts/onnx_import.py policy.onnx -o policy.dynm     # --dtype f32 stores weights as 32-bit floats
```

The network must be one chain from one input to one output: fully connected layers, each followed by at most one
activation. What can be imported:

| ONNX operation | Imported as |
|---|---|
| `Gemm` (`transA=0`; `transB` 0 or 1; `alpha`, `beta` folded into the weights) — what `nn.Linear` exports to | fully connected layer |
| `MatMul` with a constant weight, optionally followed by `Add` of a constant bias | fully connected layer |
| `Relu`, `Tanh`, `Sigmoid` directly after a fully connected layer | activation of that layer |
| `Elu` with `alpha` 1 and `LeakyRelu` with `alpha` 0.01 (the PyTorch defaults) directly after a fully connected layer | activation of that layer |
| `Clip` on the network's output, with constant `min` and `max` (either may be left out) | clip of the output, stored in the `.dynm` file |
| `Sub`, `Add`, `Mul`, `Div` by constants on the input, before the first layer, in any number and order (for example `(x - mean) / std`) | folded into the first layer's weights and bias |
| `Flatten` (`axis` 0, 1 or -1) and `Reshape` to a single row (`[n]`, `[1, n]`, `[1, -1]`, `[-1, n]`) | dropped (no effect on one row) |
| `Identity`, `Constant` | pass-through, constant weights |
| float64, float32 and float16 weights | stored as 64-bit floats, or as 32-bit floats with `--dtype f32` (the default for float32 models) |

What cannot be imported (the script names the operations and stops):

- other activations: Softplus, GELU and others; `Elu` or `LeakyRelu` with any other `alpha`; `Clip` anywhere but
  on the output;
- `Sub`, `Add`, `Mul`, `Div` anywhere after the first layer (residual connections), a constant divided by the input,
  or two activations in a row;
- branches and joins, more than one input or output, a reshape to more than one row, convolution, recurrent layers,
  attention, `Softmax`;
- networks larger than the solver's limits: 16 layers, 256 values per layer, 8192 parameters
  (2048 in the build for small devices, `--features small`).

Folding the normalisation changes the order of floating-point operations, so the result is not bit-identical to
PyTorch. The device's output is checked bit for bit against a reference of the folded network, and against the
original network within a relative error of `1e-12` (float64) or `1e-5` (float32); the reasons for these
tolerances are in `scripts/onnx_check.py`. CI checks this on Linux, macOS and Windows with a network laid out the
way `torch.onnx.export` writes `nn.Sequential(Linear, ReLU, Linear, ReLU, Linear)`, size 67-48-48-8, in float64 and
float32.

ELU uses `expm1` from the solver's own math library, so its results are identical on every device and operating
system (CI pins them on all three) but can differ in the last bit from PyTorch or onnxruntime. LeakyReLU uses the
slope 0.01 as a 64-bit number, while ONNX stores it as a 32-bit number, so results on negative inputs differ from
onnxruntime by about one part in 10<sup>8</sup>. The tolerances for both are in `scripts/onnx_check.py` (case H).
Files with ELU, LeakyReLU or a clip need a solver built from this version or later; older solvers refuse them
instead of computing something else.
