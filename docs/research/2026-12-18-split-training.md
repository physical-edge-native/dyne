# Splitting the training of small models across cheap devices

- Date: 2026-12-18
- Issue: #498
- Written by an AI assistant (Claude Code). Sources checked on 2026-12-18.

This note surveys how the *training* (not only the inference) of a small model can be split across several
cheap devices: inexpensive GPUs (graphics processors), PC CPUs and microcontrollers. It asks what each device
holds, what it sends per step, and when the split result can stay bit-for-bit equal to training the same model on
one machine. No code is changed by this note. Claims about cited work are limited to what the papers' abstracts
and official pages state; numbers are the authors' own and were not reproduced here.

## 1. How gradients and parameters are held when training is split

Training a network with SGD (stochastic gradient descent) repeats: forward pass, backward pass (backpropagation,
which computes the gradient of the loss with respect to every parameter), and an update of the parameters. A
split decides which device holds which parameters, which activations (intermediate values of the forward pass),
and which part of the data.

### 1.1 Data parallelism

Every device holds a full copy of the model and a different slice of each mini-batch. Each device computes the
gradient on its slice; the gradients are summed (or averaged) across devices; every copy then applies the same
update. Two ways to do the sum are common:

- **Parameter server.** Some nodes hold the parameters; workers push gradients and pull parameters. Dean et al.
  (NIPS 2012) used this pattern for Downpour SGD, an *asynchronous* variant in which many model replicas update
  shared parameters without waiting for each other. Li et al. (OSDI 2014) describe a general parameter-server
  framework with asynchronous communication and "flexible consistency models".
- **All-reduce.** No server; the devices combine their gradients collectively so that all end with the sum. The
  ring algorithm analysed by Patarasuk and Yuan (JPDC 2009) is bandwidth-optimal: each process sends and receives
  about 2M(N-1)/N values for a gradient of M values on N processes, independent of N for large N, at the cost of
  2(N-1) latency steps.

Traffic per step is of the order of the model size (M values), not the data size. Memory per device is the full
model, its gradient and optimizer state, plus the activations of the local slice.

### 1.2 Model (tensor) parallelism

Each layer's weight matrix is cut into pieces held on different devices; each device computes part of every
matrix product. Shoeybi et al. (Megatron-LM, arXiv 2019) split the matrix products inside each transformer layer
this way, with "a few communication operations" per layer. Memory per device drops to roughly 1/N of the
parameters, but devices must exchange partial activations (forward) and partial activation-gradients (backward)
inside every layer, so traffic is frequent and needs a fast link.

### 1.3 Pipeline parallelism

Consecutive groups of layers ("stages") are placed on different devices; activations flow forward from stage to
stage, activation-gradients flow backward.

- **GPipe** (Huang et al., NeurIPS 2019) splits a mini-batch into micro-batches so that several stages are busy
  at once, accumulates the gradients of all micro-batches, and applies one *synchronous* update per mini-batch.
  The update is mathematically the same as without the pipeline.
- **PipeDream** (Narayanan et al., SOSP 2019) overlaps *different* mini-batches across stages and keeps several
  versions of the weights ("weight stashing") so that each mini-batch's backward pass uses the weights its
  forward pass used. The schedule differs from plain sequential SGD (updates interleave across mini-batches).

Each stage only holds its own layers' parameters; the traffic per micro-batch is the activation tensor at the cut
(forward) and its gradient (backward). For small dense networks, a cut between two layers carries one vector of
width equal to the layer width per sample.

### 1.4 Local or layer-wise learning rules (no end-to-end backpropagation)

These methods give each layer or block its own objective, so no gradient has to travel back across a device
boundary:

- **Greedy layer-wise training** (Bengio et al., NIPS 2006): train one layer at a time (there as unsupervised
  pretraining), then stack.
- **Local error signals** (Nøkland and Eidnes, ICML 2019): each hidden layer is trained by small auxiliary
  sub-networks with a local prediction loss and a similarity-matching loss.
- **Decoupled greedy learning** (Belilovsky, Eickenberg and Oyallon, ICML 2020): each module is trained with a
  local auxiliary loss so that modules can be updated in parallel; the authors report convergence results and an
  asynchronous variant with a replay buffer.
- **Forward-forward** (Hinton, arXiv 2022): two forward passes (real and "negative" data), each layer maximising
  a local "goodness" on real data and minimising it on negative data. The author describes it as preliminary and
  somewhat slower and less general than backpropagation on the problems tried.

What crosses a boundary is only the forward activation. These rules change *what is learned*: the result is not
the end-to-end backpropagation result, so they cannot be checked against a single-machine backpropagation run, only
against a single-machine run of the same local rule.

## 2. Federated and decentralised learning

**FedAvg** (federated averaging; McMahan et al., AISTATS 2017): each client runs several local SGD steps on its
own data, a server averages the clients' parameters, and the average is sent back. Raw data never leave the
client, and communication is reduced by doing many local steps between averages. The result depends on the number
of local steps and on how different the clients' data are, so it is not the same as single-machine SGD on the
pooled data.

**Decentralised (gossip) SGD.** There is no server. Each device keeps its own copy of the parameters, takes a
local gradient step, and averages its copy with those of its *neighbours* in a communication graph using fixed
mixing weights. Lian et al. (NeurIPS 2017, "D-PSGD", decentralised parallel SGD) show that its total computational
complexity is comparable to centralised parallel SGD while the busiest node communicates much less, and report up
to an order of magnitude speed-up on networks with low bandwidth or high latency. Koloskova et al. (ICML 2020)
give a unified analysis that also covers changing topologies, pairwise gossip and local updates.

**Effect of topology.** In these analyses, how quickly the mixing matrix averages information over the graph
(its spectral gap) enters the convergence rate: a ring or a long chain mixes slowly, a well-connected graph mixes
quickly. Traffic per step per device is proportional to its number of neighbours times the model size. Copies on
different devices are only approximately equal at any time ("consensus" is reached asymptotically), so decentralised
SGD does not produce the single-machine iterate.

## 3. Training on microcontrollers

- **On-Device Training Under 256KB Memory** (Lin, Zhu, Chen, Wang, Gan and Han, NeurIPS 2022; the project page
  calls it MCUNetV3). The abstract states that the framework trains "under 256KB SRAM and 1MB Flash without
  auxiliary memory", using less than 1/1000 of the memory of PyTorch and TensorFlow while matching accuracy on the
  visual-wake-words task. The techniques are quantisation-aware scaling (to stabilise 8-bit training), sparse
  update (skipping gradients of less important layers and sub-tensors), and a training engine that prunes the
  backward graph and moves automatic differentiation to compile time.
- **TinyTL** (Cai, Gan, Zhu and Han, NeurIPS 2020). Observes that activations, not the number of trainable
  parameters, dominate training memory; freezes the weights and trains only biases plus a small "lite residual"
  module. The abstract reports up to 6.5x memory saving over fine-tuning the full network with little accuracy
  loss.

Both target *fine-tuning* of a pre-trained model on one device, not training split across devices. The memory
lesson carries over: on a microcontroller, stored activations for the backward pass dominate, so a split that
keeps fewer activations per device (pipeline stages, or local rules) matters more than splitting parameters.

## 4. Training graph neural networks on a partitioned graph

A GNN (graph neural network) updates each vertex from its neighbours' features, layer by layer. When the graph is
partitioned across devices, a vertex near a cut needs neighbours owned by another device. The usual remedy is
*halo* (also "ghost") vertices: copies of remote neighbours whose features are fetched before each layer.

- **DistDGL** (Zheng et al., IA3 workshop at SC20, arXiv 2020) trains on mini-batches sampled from a graph
  partitioned with METIS (a min-edge-cut partitioner) and co-locates data with computation to reduce traffic.
- **PipeGCN** (Wan et al., ICLR 2022) addresses full-graph training, where each layer of each iteration must
  exchange boundary-vertex features (forward) and feature gradients (backward) between partitions. PipeGCN overlaps
  this exchange with computation by using features and gradients from the *previous* iteration, analyses the
  resulting staleness, and adds a smoothing correction. The authors report the same accuracy as the non-pipelined
  version with higher throughput.

What is exchanged per step is therefore: per layer, the features of boundary vertices (forward) and their
gradients (backward), plus a gradient all-reduce for the shared weights (the GNN's weights are the same on all
partitions). This is structurally the same as the halo exchange of a partitioned grid solver, with an extra
reduction for the shared parameters.

## 5. Costs

| Method | Memory per device | Traffic per step | Sensitive to |
|---|---|---|---|
| Data parallel (all-reduce) | full model, gradient, optimizer state, local activations | about 2M values per device (ring) | the slowest device (synchronous) |
| Parameter server | full model on workers; shards on servers | M up, M down per worker | server link; staleness if asynchronous |
| Tensor parallel | about 1/N of parameters | partial activations every layer | link latency |
| Pipeline | own stages' parameters and activations | activation and its gradient at each cut | balance of stages; pipeline "bubbles" |
| Local rules | own layers only | forward activation only | — (but a different result) |
| Decentralised SGD | full model | M per neighbour | topology (mixing speed) |
| Partitioned GNN | own vertices, halo, full (small) weights | halo features and gradients per layer + weight reduction | edge cut |

**Stragglers and lost messages.** Synchronous schemes wait for the slowest device. Asynchronous schemes do not
wait: Hogwild! (Recht et al., NIPS 2011) lets threads update shared memory without locks, and Downpour SGD lets
replicas use stale parameters. Stale Synchronous Parallel (Ho et al., NIPS 2013) bounds how many steps a worker's
view may lag and gives a correctness proof under that bound. All of these trade the single-machine iterate for
throughput: the gradient applied at a step was computed from parameters that are some steps old. A lost message
can be handled by waiting and re-sending (keeps the result, costs time) or by skipping the contribution (changes
the result).

## 6. Can bit-exactness be kept?

**Why it is usually lost.** Floating-point addition is not associative: (a+b)+c and a+(b+c) can differ in the last
bits (Goldberg, ACM Computing Surveys 1991). A gradient sum over devices is a reduction, and its result depends on
the order of the additions. Ring and tree all-reduce add in different orders, and the order also depends on the
number of devices and on which algorithm the library picks at run time. The RCCL (a NCCL-compatible collectives
library) documentation states that reduction collectives such as AllReduce "might produce different bitwise
results", and NVIDIA's Megatron deterministic-training guide recommends pinning the ring algorithm and the topology
because the tree algorithm's reduction order is not user-controllable (both confirmed only via search-engine
excerpts; the pages could not be opened from this session). PyTorch's reproducibility notes describe
`torch.use_deterministic_algorithms` to select deterministic kernels where available, and warn that fully
reproducible results are not guaranteed across releases or platforms (also confirmed via search excerpts).

**Order-independent summation.** Demmel and Nguyen (IEEE Transactions on Computers, 2015) give a summation whose
result does not depend on the order of the terms, at the cost of one reduction of a six-value accumulator per sum;
ReproBLAS (Berkeley) packages this for sums, dot products and matrix products. This makes even a dynamic reduction
order reproducible, but the result is that of the reproducible algorithm, not of a plain left-to-right sum on one
machine; the single-machine reference must use the same algorithm.

**Conditions under which split training equals single-machine training** (same data order, same initial weights,
same arithmetic on every device, no fused or reordered operations):

1. *Data split with a fixed global reduction order.* Each device computes per-sample (or per-fixed-group) gradients
   in a fixed order, and the total is formed in one global order that the single-machine run also uses, e.g. the
   devices' partial results are added in device-index order, and the single machine forms the same partial sums
   in the same grouping. A ring all-reduce with a fixed number of devices is also reproducible run to run, but it
   equals the single-machine sum only if the single-machine run reproduces the ring's grouping.
2. *Model split where every parameter is owned by exactly one device.* If each parameter's update is computed on
   one device with exactly the operations the single machine uses (pipeline stages with synchronous GPipe-style
   updates; row blocks of a dense layer whose dot products are not split), the only things exchanged are values
   that are copied, not re-added. Copying a value is exact, so the result is bit-identical. A dot product split
   across devices (tensor parallelism along the inner dimension) needs a fixed-order reduction as in (1).
3. *Synchronous steps with lossless delivery.* Every step waits for every message (re-sending lost ones).

**What breaks it:** asynchronous or stale updates (Hogwild!, Downpour, PipeDream's interleaving, PipeGCN's
previous-iteration halos, SSP); lost messages handled by skipping; reduction order chosen at run time (library
algorithm selection, arrival order, atomic additions); a change in the number of devices when the grouping of the
sum follows the device count; FedAvg and decentralised SGD, which compute a different iterate by design; and local
learning rules, which optimise a different objective (these can be bit-exact only against a single-machine run of
the *same* local rule).

## 7. Relevance to Dyne

Dyne already splits physics solvers and the inference of small dense networks (the `.dynm` model files, split by
rows of a layer) with bit-exactness against one machine, and it already has single-device trainers:
`crates/mlp-train-actor` (Levenberg-Marquardt, i.e. Gauss-Newton with a damping term, on a small dense network;
the source notes that all sums are in a fixed order) and `crates/heat1d-pinn-actor` (a time-discretised
physics-informed network, trained per time step). Dyne's model is a deterministic simulator with fixed-order
exchange between neighbours. Against that model:

- **Fit well.**
  - *Model split with one owner per parameter* (section 6, condition 2): rows of a dense layer split across
    devices, each device computing complete dot products for its rows, in forward and backward. Only copied
    values cross the boundaries; this is the training analogue of the existing row split for inference.
  - *Synchronous pipeline (GPipe-style)* for layer-wise splits of small networks: the update is applied once per
    mini-batch after all micro-batches, so it matches the single-machine update if gradient accumulation over
    micro-batches follows a fixed order.
  - *Data split with a fixed global reduction order*, implemented as a fixed-order chain or tree over the device
    graph that the single-machine reference reproduces (section 6, condition 1). For Levenberg-Marquardt, the
    reduced quantities are JᵀJ and Jᵀr (J is the Jacobian of the residuals); these are larger than a gradient
    (P×P values for P parameters), which limits it to very small networks.
  - *Partitioned-graph training with halo exchange* (section 4) in its synchronous form maps onto Dyne's existing
    interface exchange; the shared-weight reduction needs condition 1.
  - *Local learning rules* fit Dyne's neighbour-only exchange and can be bit-exact against a single-machine run of
    the same rule, but they are not comparable to end-to-end training and would need their own accuracy study.
- **Do not fit the bit-exactness promise.** Asynchronous SGD (Hogwild!, Downpour), bounded-staleness schemes
  (SSP, PipeDream, PipeGCN), FedAvg and gossip/decentralised SGD. They can still be useful when message loss or
  delay is accepted, but their check would be an accuracy bound stated in advance, not bit equality.
- **Memory.** The microcontroller results (sections 3 and 5) suggest that activation storage, not parameters,
  sets the limit on a board; for Levenberg-Marquardt, the P×P normal-equation matrices do (`mlp-train-actor`
  reserves two of them statically). Whether a split reduces the per-device peak for Dyne's trainers is not
  measured here.

This note does not claim that splitting training in Dyne is faster, cheaper or better than any existing system;
it only sorts the known methods by whether they are compatible with Dyne's bit-exact check.

## Sources

All were opened or confirmed through their official listing on 2026-12-18. Items marked (excerpt) were confirmed
through search-engine excerpts of the official page, because the host could not be reached from this session.

- Belilovsky, E., Eickenberg, M., Oyallon, E. (2020). Decoupled Greedy Learning of CNNs. ICML 2020, PMLR 119:736–745. https://proceedings.mlr.press/v119/belilovsky20a.html
- Bengio, Y., Lamblin, P., Popovici, D., Larochelle, H. (2006). Greedy Layer-Wise Training of Deep Networks. NIPS 19, 153–160. https://papers.nips.cc/paper/3048-greedy-layer-wise-training-of-deep-networks
- Cai, H., Gan, C., Zhu, L., Han, S. (2020). TinyTL: Reduce Memory, Not Parameters for Efficient On-Device Learning. NeurIPS 2020. https://proceedings.neurips.cc/paper/2020/hash/81f7acabd411274fcf65ce2070ed568a-Abstract.html (arXiv:2007.11622)
- Dean, J., Corrado, G., et al. (2012). Large Scale Distributed Deep Networks. NIPS 25. https://papers.nips.cc/paper/2012/hash/6aca97005c68f1206823815f66102863-Abstract.html
- Demmel, J., Nguyen, H. D. (2015). Parallel Reproducible Summation. IEEE Transactions on Computers 64(7):2060–2070. doi:10.1109/TC.2014.2345391
- ReproBLAS project page, University of California, Berkeley. https://bebop.cs.berkeley.edu/reproblas
- Goldberg, D. (1991). What Every Computer Scientist Should Know About Floating-Point Arithmetic. ACM Computing Surveys 23(1). Reprint: https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html
- Hinton, G. (2022). The Forward-Forward Algorithm: Some Preliminary Investigations. arXiv:2212.13345. https://arxiv.org/abs/2212.13345
- Ho, Q., Cipar, J., Cui, H., et al. (2013). More Effective Distributed ML via a Stale Synchronous Parallel Parameter Server. NIPS 26. https://proceedings.nips.cc/paper_files/paper/2013/file/b7bb35b9c6ca2aee2df08cf09d7016c2-Paper.pdf
- Huang, Y., et al. (2019). GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism. NeurIPS 2019. https://research.google/pubs/gpipe-efficient-training-of-giant-neural-networks-using-pipeline-parallelism/
- Koloskova, A., Loizou, N., Boreiri, S., Jaggi, M., Stich, S. (2020). A Unified Theory of Decentralized SGD with Changing Topology and Local Updates. ICML 2020, PMLR 119:5381–5393. https://proceedings.mlr.press/v119/koloskova20a.html
- Li, M., Andersen, D. G., Park, J. W., Smola, A. J., et al. (2014). Scaling Distributed Machine Learning with the Parameter Server. OSDI 2014, 583–598. https://www.usenix.org/conference/osdi14/technical-sessions/presentation/li_mu
- Lian, X., Zhang, C., Zhang, H., Hsieh, C.-J., Zhang, W., Liu, J. (2017). Can Decentralized Algorithms Outperform Centralized Algorithms? A Case Study for Decentralized Parallel Stochastic Gradient Descent. NIPS 2017. https://arxiv.org/abs/1705.09056
- Lin, J., Zhu, L., Chen, W.-M., Wang, W.-C., Gan, C., Han, S. (2022). On-Device Training Under 256KB Memory. NeurIPS 2022. https://arxiv.org/abs/2206.15472
- McMahan, H. B., Moore, E., Ramage, D., Hampson, S., Agüera y Arcas, B. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017, PMLR 54:1273–1282. https://proceedings.mlr.press/v54/mcmahan17a.html
- Narayanan, D., et al. (2019). PipeDream: Generalized Pipeline Parallelism for DNN Training. SOSP 2019. https://www.pdl.cmu.edu/PDL-FTP/BigLearning/sosp19-final271_abs.shtml
- Nøkland, A., Eidnes, L. H. (2019). Training Neural Networks with Local Error Signals. ICML 2019, PMLR 97:4839–4850. https://proceedings.mlr.press/v97/nokland19a.html
- Patarasuk, P., Yuan, X. (2009). Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations. Journal of Parallel and Distributed Computing 69:117–124. doi:10.1016/j.jpdc.2008.09.002
- Recht, B., Ré, C., Wright, S., Niu, F. (2011). Hogwild!: A Lock-Free Approach to Parallelizing Stochastic Gradient Descent. NIPS 24, 693–701. https://papers.nips.cc/paper/2011/hash/218a0aefd1d1a4be65601cc6ddc1520e-Abstract.html
- Shoeybi, M., et al. (2019). Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv:1909.08053. https://arxiv.org/abs/1909.08053
- Wan, C., Li, Y., Wolfe, C. R., Kyrillidis, A., Kim, N. S., Lin, Y. (2022). PipeGCN: Efficient Full-Graph Training of Graph Convolutional Networks with Pipelined Feature Communication. ICLR 2022. https://arxiv.org/abs/2203.10428
- Zheng, D., et al. (2020). DistDGL: Distributed Graph Neural Network Training for Billion-Scale Graphs. IA3 workshop at SC20; arXiv:2010.05337. https://arxiv.org/abs/2010.05337
- (excerpt) PyTorch documentation, "Reproducibility" notes. https://pytorch.org/docs/stable/notes/randomness.html
- (excerpt) AMD ROCm documentation, RCCL "Determinism of NCCL Reductions". https://rocm.docs.amd.com/projects/rccl/en/develop/userguide/source/usage/determinism.html
- (excerpt) NVIDIA Megatron Core developer guide, "Deterministic Training". https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/deterministic-training.html
