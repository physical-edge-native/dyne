# How Dyne computes on a GPU (2027-01-01)

Written by an AI assistant (Claude Code) for issue #569. It compares the ways in which the parts of a divided model
can be computed on a GPU and recommends one.

**Provisional decision of the maintainer, 2027-01-01** (passed on by the coordinating agent): option (c) below. Neural
networks go through ONNX Runtime, CUDA first; physics simulation gets CUDA kernels of Dyne's own as the second step;
results agree with the CPU within a stated tolerance, never bit for bit.

## Recommendation

**Both, by kind of problem (option c).**

- **Neural networks:** each part is written as an ONNX file and ONNX Runtime computes it, with its CUDA provider first
  and its DirectML provider for Windows PCs without an NVIDIA GPU.
- **Physics simulation:** kernels of Dyne's own in CUDA, compiled at run time. This comes second, as a separate issue
  (#471 is its earlier plan).
- **In either case the promise is agreement with the CPU within a stated tolerance, never bit equality.**

Reasons: the operators of neural networks are many, and ONNX Runtime has tuned GPU code for them; a few stencils are
what physics needs, and there ONNX is an awkward form while a kernel is short.

## The options

| | (a) ONNX Runtime | (b) kernels of Dyne's own | (c) both, by kind |
|---|---|---|---|
| Neural networks | yes: the operators its provider has | each operator to be written and tuned | ONNX Runtime |
| Physics simulation | not a fit: a stencil can be forced into `Conv`, but collisions, walls and fluxes become long chains of operators | yes | own kernels |
| Work | small: a writer of parts and a runner | large for networks, moderate for heat, waves and lattice Boltzmann | (a), then the small part of (b) |
| Windows, Linux | CUDA: both. DirectML: Windows only | CUDA: both. wgpu: both | as (a) and (b) |
| GPUs | CUDA: NVIDIA. DirectML: any with DirectX 12 | CUDA: NVIDIA. wgpu: any | as (a) and (b) |
| Double precision | CUDA: yes for `MatMul`, `Gemm`, `Conv` and others. DirectML: no | CUDA: yes. wgpu: only on Vulkan, as a native extra | yes with CUDA |
| Bit equality with the CPU | no: the order of a sum is the library's | possible in principle for add and multiply, unproven; not promised | not promised |

## Facts, with their sources

**ONNX Runtime, CUDA provider** ([documentation][ort-cuda])
- Packages from 1.27 on are built with CUDA 13.0 and cuDNN 9; separate packages for CUDA 12.8 exist.
- `pip install onnxruntime-gpu[cuda,cudnn]` brings the CUDA and cuDNN libraries, and `onnxruntime.preload_dlls()`
  loads them, so no CUDA toolkit has to be installed. Wheels exist for Windows and Linux ([PyPI][ort-gpu]).
- The list of kernels ([OperatorKernels.md][kernels]) has `double` for `MatMul`, `Gemm`, `Conv`, `Relu`, `Softmax`,
  `Add`, `Gather` and `Tanh` with CUDA. **The CPU provider has `Conv` for `float` only**, so a `double` model with
  convolutions has no comparison through ONNX Runtime on the CPU; the reference is Dyne's own arithmetic.

**ONNX Runtime, DirectML provider** ([documentation][ort-dml])
- "DirectML is in sustained engineering": supported, and new work goes to WinML. Its kernels for `MatMul`, `Gemm` and
  `Conv` take `float` and `float16` only. Its newest package on PyPI is 1.24.4, while `onnxruntime-gpu` is at 1.32.0.
- It needs DirectX 12 and no separate libraries, which makes it the small download (23 MB).

**CUDA** ([release notes of 13.0][cuda-13], [NVRTC][nvrtc])
- CUDA 13 removed support for the architectures Maxwell, Pascal and Volta; Turing and newer remain. Its driver branch is
  r580 or newer. A GTX 1660 SUPER is a Turing card of compute capability 7.5 ([comparison of GeForce cards][geforce]),
  so it works with driver 610.88. The GTX 1060 that #471 names is a Pascal card and would need the packages for CUDA 12.
- Joining a multiplication and an addition into one rounding is on by default and `--fmad=false` turns it off. A kernel
  of Dyne's own could therefore keep the CPU's operations; that is a thing to measure, not to promise.

**wgpu** ([source of its features][wgpu]): 64-bit floating point (`SHADER_F64`) is "a native only feature", on Vulkan
only, and "frequently between 16 and 64 times slower" than 32-bit. Dyne's solvers are in 64 bits, so wgpu is not the
first choice; it is the way to GPUs of other makers in 32 bits, if that is wanted.

**Licences**: Dyne distributes none of the GPU software; the user installs it.

| Software | Licence |
|---|---|
| ONNX Runtime ([LICENSE][ort-licence]) | MIT |
| CuPy ([PyPI][cupy]) | MIT |
| `cudarc`, CUDA from Rust ([Cargo.toml][cudarc]); `ort`, ONNX Runtime from Rust ([Cargo.toml][ort-rs]) | MIT or Apache-2.0 |
| CUDA runtime libraries ([PyPI][cuda-rt]) | NVIDIA's proprietary licence |

NVIDIA's pages could not be opened from the machine this was written on; the statements on CUDA 13, NVRTC and the card
are from search extracts of those pages. That double-precision operations are rounded as IEEE 754 asks was not confirmed.

## What is built now

The crate `crates/dyne-gpu`:

1. **A backend interface** (`Backend`): load a part, compute it, say which device and which agreement with the CPU. A
   physics kernel can implement it too.
2. **The reference**: Dyne's own arithmetic on the CPU, as a backend.
3. **Parts as ONNX files**: what each device computes between two exchanges is one file, which holds only the weights
   it reads. Read back and computed with Dyne's own arithmetic on the CPU, the files give **the bits** of the undivided
   model; the tests check it. So a difference on a GPU comes from the GPU's arithmetic and not from the division.
4. **ONNX Runtime as a backend**, behind the Cargo feature `onnxruntime`, which is off by default.

Choices made on the way:

- **ONNX Runtime runs in a Python process that stays open**, as `dyne-split` already calls it for operators it lacks.
  *Alternative:* the Rust crate `ort`. It is a release candidate (2.0.0-rc.15) and would add a large dependency; the
  Python package also brings the CUDA libraries. The cost is that the values pass through a pipe.
- **No silent fall-back.** ONNX Runtime goes on with the CPU when a GPU provider cannot start. Here that is an error.
  `auto` tries CUDA, then DirectML, and never the CPU, which has to be asked for by name.
- **The tolerance is set before measuring**: `|gpu - cpu| <= t * (1 + |cpu|)`, with `t = 1e-4` for a model in 32 bits
  (the measure `dyne-split` already uses for ONNX Runtime) and `t = 1e-9` for one in 64 bits.

## State on 2027-01-01

- Nothing has run on a GPU yet. `scripts/gpu_check.py` does it with one command on a PC that has one (`hands-on`).
- Through ONNX Runtime's CPU provider, dense layers, an attention layer and convolutions, whole and in two parts, differ
  from Dyne's own arithmetic by at most 4.2e-6 in 32 bits and 5.0e-15 in 64 bits, in the measure above (without the
  64-bit convolution, which that provider lacks).

## The physics kernels (second step, #585)

One kernel, `crates/dyne-gpu/src/flux_step.cu`, computes the flux form of heat, wave and vibration. The grid's shape, walls
and edges are in tables of neighbours and coefficients, so the kernel is the same for 1, 2 and 3 dimensions.

- **Tested without a GPU by compiling the same source with a C compiler.** It then gives the bits of the solver on one CPU,
  in 32 and 64 bits, whole and in parts. *Alternative:* a second version of the arithmetic in NumPy. Rejected: it would
  test the copy and not the kernel.
- **CuPy compiles and starts it** (`RawModule`, with `--fmad=false`), from a Python process like ONNX Runtime's.
  *Alternative:* `cudarc` from Rust, which needs the CUDA libraries found at run time by other means.
- **The parts exchange values, not fluxes.** Both sides of a cut face compute the same flux from the same two numbers.
- Since no multiplication is joined with an addition, a GPU may well give the CPU's bits here. The check command reports
  whether a run did; the promise stays the tolerance.

Next candidates: the lattice Boltzmann method, then Poisson problems.

## In `dyne run` (third step, #600)

The runner for parts in turns (#570) takes an **engine** per device (`dyne_split::engine`). It hands over the operators that
a device computes without waiting for another one, and keeps the order, the values and the messages to itself. There is no
second runner.

- **The program is `dyne-gpu`**, which has every command of `dyne` and `run --engine auto|cuda|directml|cpu`.
  *Alternative:* the option in `dyne` itself. The engines are in the crate `dyne-gpu`, which needs `dyne-split`, so `dyne`
  cannot contain them; it says so when it is asked for one.
- **The devices of the class `gpu` get the engine**, the others compute with Dyne's own arithmetic. A plan without such a
  device is refused with the option. Without the option nothing changes, and a plan with a `gpu` runs on the CPU as before.
- **The report states the tolerance**, and `--verify-single` compares within it. A saved run goes on with the same engines
  only, so that a result never loses that statement.
- **For models and physics problems split with `--parts` only.** A part whose weights are read in pieces is refused.
- **Heat, wave and vibration go to the kernel** (`--engine auto|cuda`; `cpu` is the kernel compiled by a C compiler). The
  slab that is loaded goes to the GPU with its border, all steps of the load are computed there, and the slab comes back.
  This form of the kernel works out the neighbours from the grid's shape: tables of them take about four times the memory
  of the values, and problems are computed in turns because memory is short.

Limits: the memory in the plan is counted for Dyne's own arithmetic, and ONNX Runtime may take more. The estimated time does
not know how long it takes to write a part as an ONNX file and to start it, which for small models is most of the time.

## Not in these steps

- training on a GPU;
- the lattice Boltzmann method, Poisson problems and transport on a GPU;
- any statement about speed: nothing has been measured on a GPU yet.

[ort-cuda]: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
[ort-dml]: https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
[ort-gpu]: https://pypi.org/project/onnxruntime-gpu/
[ort-licence]: https://github.com/microsoft/onnxruntime/blob/main/LICENSE
[kernels]: https://github.com/microsoft/onnxruntime/blob/main/docs/OperatorKernels.md
[cuda-13]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html
[nvrtc]: https://docs.nvidia.com/cuda/nvrtc/index.html
[geforce]: https://www.nvidia.com/en-me/geforce/graphics-cards/compare/
[wgpu]: https://github.com/gfx-rs/wgpu/blob/trunk/wgpu-types/src/features.rs
[cupy]: https://pypi.org/project/cupy-cuda13x/
[cudarc]: https://github.com/chelsea0x3b/cudarc/blob/main/Cargo.toml
[ort-rs]: https://github.com/pykeio/ort/blob/main/Cargo.toml
[cuda-rt]: https://pypi.org/project/nvidia-cuda-runtime/
