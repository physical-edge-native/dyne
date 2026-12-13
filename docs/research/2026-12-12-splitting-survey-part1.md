# Splitting tools, and a first draft of Dyne's common form of splitting — part 1 (issue #324)

*Research notes, 2026-12-12. Written by an AI assistant (Claude Code, the scheduled night run) for goal 3 of pena-meta
`decisions/2026-12-11-dyne-as-partitioning-library.md`. Sources were read through web search on 2026-12-12; figures
quoted from secondary summaries are marked. Part 2 covers the tools not yet checked here (section 3).*

## 1. What the decision asks of the common form

"Split a dependency graph, taking into account each device's compute, memory, power, communication cost and
deadline", with PENA's three aims and constraints:

- reduce communication;
- never move raw data across an owner's boundary;
- decide what is left to a central computer.

It also keeps three properties:

- the split result equals the unsplit result bit for bit;
- operation stays correct under message loss and delay;
- microcontrollers are in scope.

## 2. Tools checked so far

| tool | what it splits | how it chooses the split | assumptions | for Dyne |
|---|---|---|---|---|
| **METIS / ParMETIS** (Karypis & Kumar, SIAM J. Sci. Comput. 1998; Schloegel, Karypis & Kumar on multi-constraint) [metis-siam][metis-mc] | a graph (mesh, matrix) into k parts | multilevel: coarsen, partition the small graph, refine while un-coarsening. Minimises the edge cut or the total communication volume, under one or several balance constraints (multi-constraint: one weight per vertex per resource) [metis-man] | one machine computes the split; parts are assumed to be on comparable processors; the network is not modelled beyond the cut | **directly reusable as a model.** Several balance constraints per vertex map to "compute, memory, power" per device. Missing: per-device capacities that differ widely (an ESP32 next to a GPU), per-link costs, and owner boundaries |
| **MPI** (with PETSc and others built on it) | the program's data, by the programmer or a library (PETSc's distributed arrays) | by hand or by a partitioner such as METIS | one administrator, a reliable fast network, processes that do not leave. **Bit-exact results are not guaranteed** when the process count changes: reductions follow a tree that depends on the layout, and floating-point addition is not associative. Implementations keep a fixed order for a fixed configuration, but not across configurations [mvapich][balaji] | Dyne's rule of the same arithmetic in the same order on every split (theory note T1) is the stronger guarantee; it holds across splits because Dyne avoids global reductions in the step. Worth stating clearly in the bit-exactness document (goal 4) |
| **GSPMD / JAX sharding** (Xu et al., arXiv 2105.04663, 2021) [gspmd] | tensors of an ML computation graph across accelerators | the user annotates a few tensors (under 1 % in a large Transformer); the XLA compiler completes the sharding for the graph and emits one program for all devices [gspmd-blog] | identical accelerators (TPU or GPU pods), a fast interconnect, one administrator, a single program | the idea of **annotating a few places and letting a compiler complete the split** fits Dyne's goal of splitting a model the user brings. Its cost model assumes uniform devices and links, so it does not cover mixed microcontrollers and radios |
| **Split computing: Neurosurgeon** (Kang et al., ASPLOS 2017) [neuro] | a DNN at the layer level, between one phone and a data centre | predicts each layer's latency and energy on both sides and picks the cut that minimises latency or energy; adapts when the server is loaded. Reported average 3.1× faster than all in the cloud (secondary summary) [neuro-blog] | two parties, one cut, the data centre reachable | the cost per layer per device, and the choice of a cut by latency *or energy*, is the closest match to "decide what is left to a central computer". Dyne needs many devices and owner boundaries, not one cut |
| **Distributed DNN inference on microcontrollers** (Lu et al., "Split CNN inference on networked microcontrollers", arXiv 2605.09357, 2026; Bolat et al., DDSNN, Sensors 2025) [splitcnn][ddsnn] | a CNN across 2–8 MCUs (simulated up to 120), at sub-layer granularity; or layer by layer across MCUs of a sensor network | to fit peak RAM per device; latency falls as MCUs are added until communication dominates | MCUs on one network; a coordinator in some designs; layer-wise splits keep float32 | **the nearest prior work for the "small NN on ESP32s" prototype (goal 5).** Neither states bit-exactness against the unsplit model as a requirement (to check in the full texts) |
| **Distributed estimation in sensor networks** (Olfati-Saber, Kalman-consensus filter, 2005–2009) [ks] | a central Kalman filter into local filters on the sensors | each node exchanges only with its neighbours (consensus), instead of all-to-all, which scales as O(n²) | the network's graph is given; convergence and stability results under conditions (the 2009 paper; not read here) | **the same "neighbours only" principle as Dyne.** Its results are about the estimate converging, not about matching a centralised computation bit for bit |

## 3. Not yet checked (part 2)

- **DeepSpeed** (ZeRO, pipeline parallelism).
- **Federated learning** (FedAvg and its assumptions about clients and a server).
- **ROS 2** (its distributed nodes and DDS).
- **preCICE**, beyond what `docs/research/2026-12-11-mixed-solver-stability.md` already covers.
- **PETSc** in detail.
- **TinyML runtimes' own splitting** (TensorFlow Lite Micro, CMSIS-NN), and the systems that the 2026 MCU paper compares against.
- **Edge orchestration** (KubeEdge and similar). Not in the decision's list, but often cited.

For each: where it assumes a single administrator and a data centre's fast network, with sources.

## 4. First draft of the common form

**A problem** is a directed graph `G = (V, E)`.

- **Vertices** are units of work and state:
  - a grid point or a block of points, for a PDE;
  - a joint or a limb, for a body;
  - an operator or a slice of one, for a neural network.

  Each vertex carries its compute per step, its memory, and an owner. The owner is whose data the vertex holds; raw
  sensor data is owned where it is measured.
- **Edges** are values that must cross from one vertex to another every step (or every k steps), with their size in
  bytes.

**The compute at hand** is a graph `D` of devices and links.

- **Devices** have compute per second, memory, energy per operation, a power budget and an owner domain. The energy
  numbers are what #247/#308 measure for the ESP32.
- **Links** have bandwidth, latency, loss and energy per bit.
- **One device may be a central computer.**

**A split** maps `V → D`. Its costs are:

- **per device:** the compute time per step; it must meet the deadline (the delay of one step, goal 6);
- **memory per device:** must fit;
- **communication:** the bytes over each link per step, and their energy;
- **energy per device per step:** must stay within the power budget.

**Hard constraints:**

- (i) no edge that carries raw data crosses an owner boundary;
- (ii) the computation of every vertex is the same arithmetic in the same order wherever it runs. This is what gives
  bit-exact results across splits, and it excludes splits that change the order of a reduction. Such splits are
  allowed only if marked as not bit-exact.

**Objective:** minimise communication (energy or bytes) subject to the deadline, memory and power, then decide which
vertices go to the central computer, if one is present.

**Dyne's existing splits as instances:**

- the 1D chain (#203): a path graph cut into intervals;
- 2D/3D regions (dyne-sim2d, dyne-native): a grid graph cut into rectangles, with the halo as the edges;
- the mixed classical/learned chain: vertices with different compute per step on different devices.

The structure-aware split (rectangles for a grid; per leg for erg) is compared with a general partitioner such as
METIS in goal 7.

**Open points for the design record:**

- whether time is part of the graph (pipelining steps, as in pipeline parallelism) or only space;
- how loss and delay enter the cost: Dyne's step waits for the halo, so the slowest link sets the step time;
- how the owner of a derived value is defined, for example a nudged field computed from someone's sensor.

## Sources

- [metis-siam]: Karypis & Kumar, "A fast and high quality multilevel scheme for partitioning irregular graphs", SIAM
  J. Sci. Comput. 1998. https://www.cs.albany.edu/~jhh/courses/readings/karypis.siam98.metis.pdf
- [metis-mc]: Schloegel, Karypis & Kumar, parallel multilevel multi-constraint partitioning.
  https://conservancy.umn.edu/items/a2ca4752-85ac-4dcf-a83f-b5a55662829f
- [metis-man]: METIS manual (2011). https://svn.alcf.anl.gov/repos/libs/METIS/manual/manual.pdf
- [mvapich]: MVAPICH mailing list, "MPI_Reduce(MPI_SUM) order", 2015-12.
  https://lists.osu.edu/pipermail/mvapich-discuss/2015-December/005845.html
- [balaji]: Balaji et al., reproducibility of MPI reductions, HPCC 2013.
  https://pavanbalaji.github.io/pubs/2013/hpcc/hpcc13.ndreduce.pdf
- [gspmd]: Xu et al., "GSPMD: General and Scalable Parallelization for ML Computation Graphs", arXiv 2105.04663.
  https://arxiv.org/abs/2105.04663
- [gspmd-blog]: Google Research blog, 2021-12. https://www.research.google/blog/general-and-scalable-parallelization-for-neural-networks/
- [neuro]: Kang et al., "Neurosurgeon", ASPLOS 2017. https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2017_2018/papers/kang_asplos_2017.pdf
- [neuro-blog]: The Morning Paper summary. https://blog.acolyer.org/2017/05/25/neurosurgeon-collaborative-intelligence-between-the-cloud-and-the-mobile-edge/
- [splitcnn]: Lu et al., "Split CNN Inference on Networked Microcontrollers", arXiv 2605.09357. https://arxiv.org/abs/2605.09357
- [ddsnn]: Bolat et al., DDSNN, Sensors 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC12349209/
- [ks]: Olfati-Saber, distributed Kalman filtering (2005) and the Kalman-consensus filter (2007/2009); summary of the
  line of work in https://research.unipd.it/bitstream/11577/2430412/3/DistributedKalmanFiltering.pdf
