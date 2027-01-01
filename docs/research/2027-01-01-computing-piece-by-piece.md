# Tools that compute a model piece by piece, and what is different in Dyne

Issue #570. Written by an AI assistant (Claude Code), 2027-01-01, before any code for it.

Dyne is about to get runs in which one device computes several parts one after another, because the whole does not fit in
its memory. Loading a piece, computing it and putting it away is an old idea with good tools. This note says what those
tools do, from sources that were read, and then answers plainly: what is different in Dyne, and what is not.

## What was read

| Tool | Read | How much |
|---|---|---|
| Hugging Face Accelerate | documentation: [concept guide](https://huggingface.co/docs/accelerate/concept_guides/big_model_inference), [usage guide](https://huggingface.co/docs/accelerate/usage_guides/big_modeling) | both pages |
| ZeRO-Infinity | [arXiv 2104.07857](https://arxiv.org/abs/2104.07857) | abstract, and sections 4 and 5 in part |
| ZeRO-Inference | section VI of [arXiv 2207.00032](https://arxiv.org/abs/2207.00032) | that section. The project's blog post could not be opened |
| FlexGen | [arXiv 2303.06865](https://arxiv.org/abs/2303.06865) | sections 4.2 to 4.4 and table 3; the rest was searched |
| llama.cpp | READMEs of the [server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [RPC](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md) and [completion](https://github.com/ggml-org/llama.cpp/blob/master/tools/completion/README.md) tools | RPC in full, the others in part |
| AirLLM | [README](https://github.com/lyogavin/airllm) | in full |
| Petals | [arXiv 2209.01188](https://arxiv.org/abs/2209.01188) | about two thirds |
| exo | [README](https://github.com/exo-explore/exo) | in full |
| MCUNetV2 | [arXiv 2110.15352](https://arxiv.org/abs/2110.15352) | about half |
| OPS, out-of-core stencils | [arXiv 1709.02125](https://arxiv.org/abs/1709.02125) | most of it |
| Out-of-core stencils with compression | [arXiv 2204.11315](https://arxiv.org/abs/2204.11315) | in full |

Not read, because this session's network does not reach them: the manuals of MUMPS (which can keep factors on disk), PETSc,
PyTorch and ONNX Runtime. Nothing is claimed about them. "Not stated" below means not stated in what was read.

## What they do

| Tool | Piece computed at a time | Several devices at once | Time known before the run | Same result as without |
|---|---|---|---|---|
| Accelerate | a layer; weights on GPU, then CPU, then disk. Inference only; no prefetching | layers on several GPUs, "only one GPU works at a given time" | no; a fill rule by memory | not stated |
| ZeRO-Infinity | layers, and tiles of one large operator. Training | yes: data parallel, each device fetches its share of the weights | an analysis of the bandwidth needed, in the paper | not stated |
| ZeRO-Inference | a layer, with prefetching | yes: each GPU fetches a part of a layer, then they exchange the parts | no | not stated |
| FlexGen | a layer for a block of batches; weights, activations and cache each on GPU, CPU or disk | yes: the layers in equal shares, pipeline parallel | **yes: a cost model fitted to measured hardware, and a search for the fastest policy under memory limits** | exact computation, or approximations by choice |
| llama.cpp | weights mapped from the file; some layers on GPU, others on CPU | yes: by layers or rows, also over a network | no; adjusts to fit memory | not stated |
| AirLLM | a layer, with prefetching; inference, and training of adapters | not stated | no | not stated |
| Petals, exo | nothing is put away: every device keeps its share | yes, over a network | Petals finds the quickest chain of servers by measuring | not stated |
| MCUNetV2 | a patch of the image through the first layers, **on a microcontroller** | no | searched for, per network | made to equal layer by layer |
| OPS | a tile of a grid, through 1 to 5 time steps | not with out-of-core in the paper | no; tiles are sized to the memory | not stated |
| 2204.11315 | a chunk of a grid, through 12 time steps per load | no | no | lossy compression |

Three findings of these papers bear on the design:

- **Loading can be hidden only if there is enough to compute per load.** ZeRO-Inference says that large batches "cause
  compute time to dominate the latency of fetching model weights". OPS hides the transfer for one code and not for
  another, "there is simply not enough data re-use". For a grid the means is several time steps per load.
- **Prefetching helps when a load and its computation take about as long**, and little when one of them dominates
  (ZeRO-Inference, figure 10c).
- **A cost model is not enough by itself.** FlexGen's authors: "it is common that a better policy can be obtained by
  tuning manually", and a policy sometimes runs out of memory. So an estimate has to be compared with measurements.

## What is not different in Dyne

- The idea: load a part, compute it, put it away. Prefetching the next part. Several steps of a grid per load.
- Estimating the time beforehand and choosing the fastest arrangement: FlexGen does it.
- Running in parallel and piece by piece at once: FlexGen, ZeRO-Infinity and ZeRO-Inference do it.
- Cutting one large operator into tiles: ZeRO-Infinity does it.

**For one use there is no reason to choose Dyne: generating text with a large language model on a PC or on GPUs.** The
tools above are made for that, run on GPUs and have kernels tuned for years. Dyne computes on the CPU, with one fixed order
of operations, and is slower. Nothing here should be read as a claim that Dyne is faster at anything.

## What is different

Each of these is a property Dyne has or is to get, not a result; the design record of the same day says how each is checked.

1. **The result equals the run on one device bit for bit**, whatever the number of parts and devices, and a test compares
   them. None of the sources read promises that, except in part MCUNetV2 (the same output as layer by layer, one
   microcontroller). This is the property that is worth something to a user who has to reproduce a result.
2. **One description for a neural network and for a physics simulation.** The tools for networks do not take a grid, and OPS
   does not take a network.
3. **Devices that differ**, described in one file with their memory, speed and networks. FlexGen divides the layers equally
   between equal GPUs. Petals and llama.cpp do take different devices.
4. **Going on after the whole process was stopped, with the same bits.** None of the sources describes it for inference.
   It is common practice for training, so for training the difference is only that the bits are checked.
5. **Microcontrollers in the same plan as computers.** This is an aim. The first version computes in turns on CPUs only.

Point 1 is the only one with a clear value today. Points 2 and 3 are conveniences until someone needs them. Point 5 is
not there.

## Limits of this note

The table is as good as what was read; a tool may do more than its README or paper says. Tools that were not looked at are
missing, and that they are missing means nothing.
