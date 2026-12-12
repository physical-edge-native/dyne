# Splitting tools — part 2 (issue #324)

*Research notes, 2026-12-12. Written by an AI assistant (Claude Code, the scheduled night run). Continues
`docs/research/2026-12-12-splitting-survey-part1.md` (merged in #325), which has the first draft of the common form.
Sources were read through web search on 2026-12-12. Statements that the sources did not settle are marked.*

## Tools

| tool | what it splits | how | assumptions (administrator, network, failures, determinism) | for Dyne |
|---|---|---|---|---|
| **DeepSpeed ZeRO** (Rajbhandari et al., arXiv 1910.02054) [zero][zero-blog] | the model states of data-parallel training: optimizer states, then gradients, then parameters (stages 1–3) | each worker keeps 1/N of the states instead of a full copy. Stages 1–2 keep the communication volume of plain data parallelism. The paper notes that model parallelism needs much communication between layers and suffers across nodes; it cites two DGX-2 nodes with 100 GB/s of bisection bandwidth | GPUs in clusters, one administrator, training jobs that restart from checkpoints rather than surviving a worker leaving; the reported gains were on low-bandwidth *clusters*, still far above a radio | the idea of **not replicating state that only one device needs** applies to Dyne's devices, which each hold only their region. Its bandwidth scale (GB/s) is several orders above Wi-Fi between microcontrollers, so its trade-offs do not transfer |
| **Federated learning (FedAvg)** (McMahan et al., AISTATS 2017) [fedavg] | training, across clients that keep their data | each client trains locally; a server averages the models in synchronous rounds | **a server coordinates and must be trusted** (the paper's own words); clients may be offline, on slow or expensive connections; data unbalanced and non-IID. Communication is the bottleneck: 10–100× fewer rounds than synchronised SGD | the **owner constraint** (raw data stays with its owner) is shared with PENA. The central server is not: Dyne exchanges only between neighbours, and a central computer is optional. FedAvg is about training a shared model, not splitting one computation, and it does not aim at bit-exact results |
| **ROS 2 (DDS)** [ros2-arch][ros2-dds] | a robot's software into nodes that publish and subscribe | the developer chooses the nodes; DDS discovers peers by UDP multicast (participant level) and unicast (endpoint level), with QoS (reliability, history) negotiated at discovery | no central master; but multicast is often blocked or limited on Wi-Fi and fails silently (peer lists or a discovery server are the usual workarounds). Reliable delivery needs enough history depth on lossy links | the **transport** between parts of a robot, not a splitting method: it does not decide where computation runs. Dyne's exchange (one message per neighbour per step, bit-exact) could run over it; erg's use of Dyne's wire format is an open question (#192). micro-ROS (ROS 2 on microcontrollers through an agent) was not checked here |
| **PETSc distributed arrays (DMDA)** [petsc-vec][petsc-ghost] | a structured grid across MPI processes | the user or a default gives the number of points per process along each axis; a stencil width sets the ghost region; star stencils skip corner ghosts and send fewer messages | MPI's assumptions (part 1): one administrator, a reliable fast network, a fixed set of processes | **the closest existing design to Dyne's 2D/3D regions**: per-axis block sizes, ghost width = stencil width, star vs box stencils. Dyne's 5-point stencils match a star stencil of width 1, and the k-layer wide borders of `dyne-native` match a wider stencil. The difference is Dyne's devices, loss and bit-exactness across splits |
| **TensorFlow Lite Micro** with **CMSIS-NN** [tflm][tflm-arena][cmsis] | nothing across devices: one interpreter on one microcontroller | the model runs in a fixed memory arena sized at compile time; CMSIS-NN replaces some kernels (convolution, fully connected, pooling, softmax) with optimised ones | no OS, no heap, as little as 16 KB of RAM. Whether TFLM itself supports several devices was not settled by the sources; the 2026 multi-MCU paper (part 1) built its own layer on top | **the runtime a split NN would run on each device**, comparable to Dyne's WebAssembly components and WAMR (goal 9). The splitting itself must come from elsewhere: the part-1 MCU papers, or Dyne |
| **KubeEdge** [kubeedge][kubeedge-blog] | containerised applications between a cloud control plane and edge nodes | Kubernetes scheduling, with edge nodes that keep running when the link to the cloud drops ("edge autonomy", by persisting metadata locally) | a central control plane (Kubernetes) and one administrator; edge nodes are Linux machines, not microcontrollers | **orchestration, not splitting**: it places whole services. Its offline autonomy is the closest existing statement of "keep working without the central side", which PENA also requires |

## Where they assume a single administrator and a data centre's network

Across parts 1 and 2:

- **One administrator throughout:** MPI, PETSc, METIS, GSPMD/JAX, DeepSpeed and KubeEdge.
- **A data centre's fast interconnect:** MPI, PETSc, GSPMD/JAX and DeepSpeed.
- **A trusted central server:** federated learning, explicitly.
- **Neither, but no splitting method either:** ROS 2 and the consensus filters of part 1. ROS 2 runs without a master but is a transport. Consensus filters exchange only with neighbours but split an estimator, not a general computation.
- **Microcontrollers in the same group:** only the 2025–2026 multi-MCU inference papers (part 1). Bit-exactness against the unsplit model is not stated as their requirement (to check in the full texts).

**What none of them combines:** splitting by the problem's structure, running on mixed compute down to microcontrollers, exchanging only with neighbours, keeping raw data with its owner, and results bit-exact across splits. That is the space the common form of part 1 describes. This is a description of the field as read, not a claim that Dyne is better than these tools.

## Next

- Turn the common form of part 1 into a design record in `docs/design/` once its open points are settled, after the maintainer has seen both parts.
- **The bit-exactness document (goal 4):** cite MPI's reduction-order behaviour (part 1) and PETSc's ghost regions, as the contrast and the closest relative.

## Sources

- [zero]: Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", arXiv 1910.02054. https://arxiv.org/pdf/1910.02054
- [zero-blog]: Microsoft Research blog, ZeRO & DeepSpeed. https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters/
- [fedavg]: McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data", AISTATS 2017. https://arxiv.org/abs/1602.05629
- [ros2-arch]: Macenski et al., "Robot Operating System 2: Design, Architecture, and Uses In The Wild", arXiv 2211.07752. https://arxiv.org/pdf/2211.07752
- [ros2-dds]: ROS Discourse, "ROS2 Default Behavior (Wifi)". https://discourse.ros.org/t/ros2-default-behavior-wifi/13460/15
- [petsc-vec]: PETSc manual, "Vectors and Parallel Data". https://web.cels.anl.gov/projects/petsc/vault/petsc-3.17/docs/docs/manual/vec.html
- [petsc-ghost]: PETSc manual page `DMDAGetGhostCorners`. https://web.cels.anl.gov/projects/petsc/vault/petsc-3.19/docs/_sources/manualpages/DMDA/DMDAGetGhostCorners.md.txt
- [tflm]: David et al., "TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems", arXiv 2010.08678. https://arxiv.org/pdf/2010.08678
- [tflm-arena]: Silicon Labs, TensorFlow Lite for Microcontrollers overview. https://docs.silabs.com/machine-learning/1.3.0/machine-learning-tensorflow-lite-for-microcontrollers
- [cmsis]: (CMSIS-NN kernels in TFLM, as described in [tflm-arena])
- [kubeedge]: KubeEdge repository. https://github.com/kubeedge/kubeedge
- [kubeedge-blog]: CNCF blog, "KubeEdge: cloud native edge computing", 2021-07. https://www.cncf.io/blog/2021/07/05/kubeedge-cloud-native-edge-computing/
