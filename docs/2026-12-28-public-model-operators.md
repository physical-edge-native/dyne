# Operators used by public models exported to ONNX

Status: 2026-12-28. All six models are exported and counted; five exports are checked against their original,
pi0's was compared in pieces, one after another (ONNX Runtime could not load the whole model in the 15 GiB of the computer used).
Written by an AI assistant (Claude Code) for issue #561.

Dyne reads ONNX. Before Dyne's own operators are written, this table says which ONNX operators public models
actually use, so that the operators used by the most models come first (then those with the most
occurrences). The counts come from the export scripts in `python/dyne_export/` (each writes `export.json` with
them) and the table from `python -m dyne_export.table`. The counts cover the graph, its subgraphs and local
functions; none of the six models has a subgraph or a local function.

No model and no weights are stored in this repository. Each model was downloaded from its publisher, exported
outside the repository, and checked (pi0 in pieces, see the notes): ONNX Runtime 1.29.0 (CPU, graph optimisations off, one thread) against the
original on one input, every element within `|got - expected| <= 1e-4 * (1 + |expected|)`. GraphCast's weights
are published for non-commercial use and pi0's under the terms of its base model; they and the exported files
were deleted after counting.

## The models

| model | source | how it was exported | input | opset | nodes | size |
|---|---|---|---|---:|---:|---|
| ResNet-18 | ONNX Model Zoo `resnet18-v1-7.onnx` (Hugging Face `onnxmodelzoo/legacy_models`, revision `2f03d3e5`), SHA-256 `4e8f8653…f52c` | published as ONNX; batch fixed to 1, weights moved to a separate file (`dyne_export.resnet18`) | `data` float32 [1, 3, 224, 224] | 8 | 69 | 46.8 MB, 11,699,112 parameters |
| DistilBERT SST-2 | Hugging Face `optimum/distilbert-base-uncased-finetuned-sst-2-english` `model.onnx` (revision `4fddcd23`), SHA-256 `d59a5577…c216` | published as ONNX (made by its publishers with PyTorch 1.10); inputs fixed to 1 x 16 tokens, weights moved to a separate file (`dyne_export.distilbert`) | `input_ids`, `attention_mask` int64 [1, 16] | 13 | 555 | 267.9 MB, 66,955,010 parameters |
| Depth Anything 3 small | Hugging Face `depth-anything/DA3-SMALL` (revision `e08cab65`), code `ByteDance-Seed/Depth-Anything-3` (commit `3d835ec1`) | `torch.onnx.export` (TorchScript-based, `dynamo=False`), torch 2.8.0 CPU (`dyne_export.depth_anything_3`) | `image` float32 [1, 1, 3, 224, 224] (one view, 16 x 16 patches) | 17 | 3090 | 105.3 MB, 26,179,435 parameters in the graph |
| GraphCast 1 degree | `GraphCast_small` (1.0 degree, 13 pressure levels, mesh 2to5) from the publisher's storage `dm_graphcast`, SHA-256 `e9438d8a…bc29`; code `google-deepmind/graphcast` tag `v0.1.1` (commit `97d1ad50`) | `jax2onnx.to_onnx` 0.23.0, jax 0.12.1, Python 3.12 (`dyne_export.graphcast`); one 6-hour step of the network; normalisation and the loop over steps stay outside | `grid_node_features` float32 [65160, 1, 183] | 18 | 1421 | 694.4 MB; 35,979,347 learned parameters |
| SmolVLA | Hugging Face `lerobot/smolvla_base` (revision `5e8d12a6`), code `lerobot` 0.7.1 | `torch.onnx.export` (TorchScript-based, `dynamo=False`), torch 2.12.1 CPU, Python 3.12 (`dyne_export.smolvla`); the prefix (3 camera images, language tokens, state) and ONE denoising step as one graph; the sampling loop stays outside | `images` float32 [1, 3, 3, 512, 512], `lang_tokens` int64 [1, 48], `lang_mask` bool [1, 48], `state` float32 [1, 32], `x_t` float32 [1, 50, 32], `timestep` float32 [1] | 17 | 12943 | 1598.2 MB; 393,496,416 parameters in the graph |
| pi0 | Hugging Face `lerobot/pi0_base` (revision `6e245399`), code `lerobot` 0.7.1 | `torch.onnx.export` (TorchScript-based, `dynamo=False`, `export_params=False`), torch 2.12.1 CPU, Python 3.12 (`dyne_export.pi0`); the prefix and ONE denoising step as one graph; compared with PyTorch in pieces | `images` float32 [1, 3, 3, 224, 224], `lang_tokens` int64 [1, 48], `lang_mask` bool [1, 48], `state` float32 [1, 32], `x_t` float32 [1, 50, 32], `timestep` float32 [1] | 17 | 15667 | 12,519.9 MB; 3,128,992,528 parameters in the graph |

All six use 32-bit floating point for weights and 64-bit integers for indices and shapes (GraphCast also
32-bit integers; SmolVLA and pi0 have a boolean input and boolean masks inside; pi0's constants also include 64-bit floating
point and 32-bit integers).

## Operators by model

Sorted by the number of models that use the operator, then by occurrences.

| operator | ResNet-18 | DistilBERT SST-2 | Depth Anything 3 small | GraphCast 1 degree | SmolVLA | pi0 | models | occurrences |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Add | 8 | 81 | 166 | 204 | 585 | 1211 | 6 | 2255 |
| Unsqueeze |  | 37 | 121 | 84 | 690 | 3051 | 5 | 3983 |
| Mul |  | 25 | 281 | 132 | 1356 | 1371 | 5 | 3165 |
| MatMul |  | 48 | 73 | 86 | 576 | 972 | 5 | 1755 |
| Reshape |  | 30 | 115 | 107 | 479 | 615 | 5 | 1346 |
| Concat |  | 30 | 137 | 87 | 293 | 766 | 5 | 1313 |
| Cast |  | 6 | 107 | 42 | 489 | 395 | 5 | 1039 |
| Where |  | 6 | 31 | 60 | 614 | 78 | 5 | 789 |
| Equal |  | 6 | 31 | 18 | 511 | 76 | 5 | 642 |
| Div |  | 25 | 80 | 126 | 119 | 72 | 5 | 422 |
| Sqrt |  | 13 | 36 | 42 | 64 | 234 | 5 | 389 |
| Sub |  | 13 | 20 | 126 | 58 | 2 | 5 | 219 |
| Gather |  | 16 | 150 | 36 | 8 | 5 | 5 | 215 |
| Gemm | 1 | 2 | 5 |  | 1 | 1 | 5 | 10 |
| Constant |  | 115 | 1083 |  | 4347 | 4634 | 4 | 10179 |
| Transpose |  | 24 | 49 |  | 373 | 1244 | 4 | 1690 |
| Expand |  | 6 | 47 |  | 622 | 77 | 4 | 752 |
| ConstantOfShape |  |  | 31 | 6 | 514 | 76 | 4 | 627 |
| Slice |  | 1 | 139 |  | 161 | 146 | 4 | 447 |
| Shape |  | 19 | 66 |  | 114 | 80 | 4 | 279 |
| ReduceMean |  | 26 |  | 42 | 64 | 72 | 4 | 204 |
| Softmax |  | 6 | 12 |  | 67 | 116 | 4 | 201 |
| Conv | 20 |  | 31 |  | 3 | 3 | 4 | 57 |
| ReduceSum |  |  | 1 | 42 | 1 | 1 | 4 | 45 |
| LayerNormalization |  |  | 48 |  | 75 | 165 | 3 | 288 |
| Pow |  | 13 | 28 |  | 122 |  | 3 | 163 |
| ScatterND |  |  | 6 | 18 | 110 |  | 3 | 134 |
| Cos |  |  | 26 |  | 56 | 3 | 3 | 85 |
| Sin |  |  | 26 |  | 56 | 3 | 3 | 85 |
| Sigmoid |  |  |  | 43 | 32 | 1 | 3 | 76 |
| Relu | 17 | 1 | 18 |  |  |  | 3 | 36 |
| Identity |  |  | 1 |  | 178 |  | 2 | 179 |
| Tanh |  |  |  |  | 36 | 116 | 2 | 152 |
| Neg |  |  | 35 |  |  | 71 | 2 | 106 |
| Reciprocal |  |  | 28 |  | 55 |  | 2 | 83 |
| Split |  |  | 1 |  | 55 |  | 2 | 56 |
| Erf |  | 6 | 12 |  |  |  | 2 | 18 |
| And |  |  |  |  | 10 | 4 | 2 | 14 |
| CumSum |  |  |  |  | 4 | 4 | 2 | 8 |
| Flatten | 1 |  |  |  | 3 |  | 2 | 4 |
| LessOrEqual |  |  |  |  | 2 | 2 | 2 | 4 |
| Greater |  |  |  | 42 |  |  | 1 | 42 |
| ReduceSumSquare |  |  |  | 42 |  |  | 1 | 42 |
| IsNaN |  |  |  |  | 36 |  | 1 | 36 |
| Einsum |  |  | 26 |  |  |  | 1 | 26 |
| BatchNormalization | 20 |  |  |  |  |  | 1 | 20 |
| Max |  |  |  | 18 |  |  | 1 | 18 |
| Min |  |  |  | 18 |  |  | 1 | 18 |
| Resize |  |  | 6 |  |  |  | 1 | 6 |
| Squeeze |  |  | 5 |  |  |  | 1 | 5 |
| Range |  |  | 4 |  |  |  | 1 | 4 |
| GreaterOrEqual |  |  |  |  | 3 |  | 1 | 3 |
| Clip |  |  | 2 |  |  |  | 1 | 2 |
| ConvTranspose |  |  | 2 |  |  |  | 1 | 2 |
| Exp |  |  | 2 |  |  |  | 1 | 2 |
| Tan |  |  | 2 |  |  |  | 1 | 2 |
| GlobalAveragePool | 1 |  |  |  |  |  | 1 | 1 |
| MaxPool | 1 |  |  |  |  |  | 1 | 1 |
| ReduceMin |  |  |  |  | 1 |  | 1 | 1 |
| **nodes** | 69 | 555 | 3090 | 1421 | 12943 | 15667 | | |
| **operator kinds** | 8 | 24 | 42 | 22 | 41 | 33 | | 59 |

## Notes

- **Already decomposed operators.** DistilBERT's file has no `LayerNormalization` and no `Gelu` node: its
  exporter wrote them as `ReduceMean`, `Sub`, `Pow`, `Sqrt`, `Div`, `Mul`, `Add` and `Erf`. Depth Anything 3 small
  has `LayerNormalization` (opset 17) and writes its GELU with `Erf`.
- **Shape arithmetic left by tracing.** `Shape`, and much of `Gather`, `Concat`, `Unsqueeze`, `Slice`, `Cast`,
  `Constant`, `ConstantOfShape`, `Range`, `Equal`, `Where` and `Expand`, compute shapes at run time although the
  input shapes are fixed. For DistilBERT, `python -m dyne_export.distilbert --fold-constants` lets ONNX Runtime's
  basic optimisation compute them ahead: 555 nodes become 340, and `Shape`, `Cast`, `Concat`, `Constant`, `Slice`
  and `Unsqueeze` disappear; `Equal` 1, `Expand` 6 and `Where` 6 remain because they read the attention mask,
  which is an input. The same pass also merges `MatMul` + `Add` into `Gemm` (38) with `Reshape` around it, so the
  folded graph is not the published one; the table counts the published one. Folding has not been tried on
  Depth Anything 3 small.
- **Depth Anything 3 small, what the export needed.** The newest PyTorch CPU build tried (2.16.0) has no
  TorchScript, and its exporter based on `torch.export` fails on this model (a data-dependent `int()` in the
  rotary position code); the export uses torch 2.8.0 with `dynamo=False`. Two exporter work-arounds that change
  no value are in the script: the patch positions are a constant of the fixed image size, and `Tensor.mT` is
  mapped to `Transpose`. The published checkpoint has 34,299,463 parameters; the traced graph holds 26,179,435
  (the branches that the forward pass does not use are not in it).
- **GraphCast.** The mesh is fixed, so the edge lists are constants in the file. Messages are summed into nodes
  with `ScatterND` (reduction "add") with repeated indices. ONNX Runtime 1.29.0 gave wrong results that changed
  from run to run on this graph with its default number of threads (about half of the elements outside the
  rule), and repeatable results that pass with one thread; the cause was not isolated. The reference runs of
  `dyne_export` use one thread. The layer normalisation arrives decomposed (`ReduceMean`, `Sub`,
  `ReduceSumSquare`, `Sqrt`, `Div`, guarded by `Greater` and `Where`) and the activation is `Mul(x, Sigmoid(x))`.
  jax2onnx writes broadcast constants at full size (about 14 GB); the script reduces those that do not vary
  along an axis to the form that broadcasts. The file still holds 18 all-zero tensors that the sums start
  from, which is why it is larger than its 36 million parameters. The check used a real example input
  (ERA5, 2022-01-01, normalised), largest absolute difference 1.2e-4 on values up to 49.7. The scripts
  for GraphCast and SmolVLA were run in the form they have in `python/dyne_export/` and pass, and so was pi0's
  (in pieces). The mesh has 10,242 vertices and 81,900
  directed edges (all six levels merged); the script writes it to `mesh_places.txt`.
- **SmolVLA.** The published checkpoint stores part of its weights in 16 bits (bfloat16); the script widens
  everything to 32 bits before the export. Two exporter defects are worked around in the script without
  changing a value: the patch positions of the vision encoder (written by the exporter as an invalid
  `ScatterND`) are a recorded constant for the fixed image size, and a `Cast` is put in front of `CumSum` on a
  boolean mask. The policy has 450,046,176 parameters; the parts this pass does not reach are not in the graph.
  Largest absolute difference to PyTorch 3.9e-6 on values up to 4.7. Most `Equal`, `Where`, `Expand`,
  `ConstantOfShape`, `Shape` and `Constant` nodes are mask and shape arithmetic left by tracing.
- **pi0.** The checkpoint is 14 GB of 32-bit values, more than the memory of the computer used (15 GiB) can
  hold twice. The script builds the model with empty parameters, maps the checkpoint, exports the graph alone
  and then points the graph's parameters at one separate file written in a stream. Because the exporter did
  not hold the weights it folded no constants: every dense layer is `Transpose` of its weight and `MatMul`,
  which is why `Transpose` and `Unsqueeze` are so frequent. The graph passes the ONNX checker and strict shape
  inference. ONNX Runtime 1.29.0 could not load it whole in 15 GiB (it keeps separate weights as private
  memory). `--check-piece-gib` therefore cuts the nodes, in the order of the file, into pieces with at most 2 GiB of
  weights and runs one after another; with graph optimisations off every node is computed as in the whole model.
  Seven pieces, 70 s: largest `|got - expected| / (1 + |expected|)` against PyTorch 2.3e-6. The model has **not** been
  run in ONNX Runtime as a whole. No file of the base model's gated repository was needed.
- **Depth Anything 3 large (1.1)** was exported with the same script and checked (largest absolute difference
  1.8e-4, within the rule): 4865 nodes and the same operator kinds as the small model, with more occurrences.
  It is not a column of the table. Its licence is stated differently in two official places (the model card
  and the code's README); it was treated as non-commercial and deleted after counting.
- **SmolVLA, pi0 and GraphCast through Dyne.** Each whole model was run by Dyne's own operators on one device
  (`dyne-onnx-run --graph`), split with `dyne partition --fallback forbid` over CPUs of 16 GB, and the split was run with
  `dyne run --verify-single`, which also computes the model on one device and compares the bits. Release build, one
  thread, in a container with 4 cores (x86-64) and 15 GiB. Other work ran on the machine at the same time, so the times
  are upper values, not a measurement of speed. The input is that of the export; the difference is the largest
  `|got - expected| / (1 + |expected|)` against the framework the model comes from (PyTorch, JAX).

  | model | points | one device: time, peak memory | largest difference |
  |---|---:|---:|---:|
  | SmolVLA | 1,269,096,759 | 237 s, 1.7 GiB | 3.4e-6 |
  | pi0 | 1,188,931,906 | 482 s, 3.3 GiB | 3.2e-6 |
  | GraphCast, 1 degree | 2,605,731,864 | 1,006 s, 1.7 GiB | 4.3e-5 |

  | model | devices | `dyne partition`: time, peak memory | bytes sent | split run and run on one device: time, peak memory | same bits |
  |---|---:|---:|---:|---:|---|
  | SmolVLA | 2 | 465 s, 2.0 GiB | 208,453,888 | 802 s, 1.7 GiB | yes |
  | pi0 | 2 | 841 s, 3.7 GiB | 353,954,624 | 1,536 s, 3.7 GiB | yes |
  | GraphCast, 1 degree | 4 | 476 s, 5.4 GiB | 6,219,679,684 | 2,407 s, 6.9 GiB | yes |

  GraphCast's partition was timed after the making of the coupling graph had been sped up, the other two before.
  The bytes sent are those the plan states. pi0's parts keep 4.95 and 8.26 GB. Two devices with Dyne's default of 4 GiB
  each cannot hold its weights; `dyne partition` says so after 6 s. ONNX Runtime computed pi0 in seven pieces, and the
  split differs from it by 3.2e-6. GraphCast's four parts keep 1.07 to 1.57 GB.
  Its split has 3,479,161 units (an operator at one node or edge) and 7,871,480 couplings; `graph.dcg` takes 2.7 GB on disk.
  The peak memory of its split run is that of checking the plan first; computing held at most 2.6 GiB.

  A limit: what `dyne partition` and the check of a plan hold grows with the number of units, not only with the size of
  the model. For GraphCast that is about 5.5 GB: millions of units, couplings and rows that say how long values are kept,
  held once as the graph and once more in the matcher. The models with tokens or image rows as units stay far below it
  (SmolVLA 17,595 units, pi0 20,899).

  **One training step of the whole GraphCast** (2026-12-29; stochastic gradient descent, real input, drawn targets), on
  the same four devices with `--task train --recompute 12 --parameters parameters.txt --train-guarantee deterministic
  --fallback-plans never`: 256 learned tensors with 35,453,011 numbers. The loss is that of one device, the updated
  parameters differ by 1.1e-8 (relative L2), and the 6,590,504,368 bytes sent are those of the plan on every interface.
  The plan took 1,178 s and 10.2 GiB; `dyne run`, which checks and makes the split again and takes the step on the split
  and on one device, 8,154 s and 12.5 GiB. A second run gave the same bits. The step was compared with Dyne on one device, not with JAX. Without the list
  of learned tensors every stored number is trained, also 42 constants that are NaN in the exported file (the layer
  normalisation's branch for a count of zero, never taken), and the command reports a result that is not finite.

  Earlier on the same day `dyne partition` did not fit pi0 into 15 GiB, and three cuts of it were split instead
  (published weights, fewer layers; **they are not pi0**, and their outputs mean nothing). With 1, 1 and 4 language
  layers they differed from ONNX Runtime by 2.8e-6, 2.8e-6 and 6.5e-6.
- **Operators of Dyne's first list that none of the six models uses:** `AveragePool`, `Elu`, `LeakyRelu`, and
  `Gelu` as an operator (GELU always arrives as `Erf`, `Tanh` or their decomposition).
- **Batched `MatMul`.** In DistilBERT and Depth Anything 3 small, `MatMul` multiplies tensors of three and four
  dimensions (attention), not only matrices.

## The models run by Dyne on one device

Measured on 2026-12-28. Each exported file was read as Dyne's graph of operators and run on one device
(`dyne_split::oprun`, one thread), on the input the export was checked with. Expected values: the published ONNX
file in ONNX Runtime 1.29.0 (optimisations off, one thread) for the first two, PyTorch 2.8.0 for the third and
PyTorch 2.12.1 for the fourth. SmolVLA's run held at most 1.8 GB.

| model | computing nodes | points | largest `|got - expected| / (1 + |expected|)` | time |
|---|---:|---:|---:|---:|
| ResNet-18 | 48 | 2,836,456 | 3.3e-6 | 18 s |
| DistilBERT SST-2, 16 tokens | 272 | 775,362 | 4.4e-7 | 6 s |
| Depth Anything 3 small, 1 view, 224 x 224 | 949 | 30,625,685 | 5.2e-7 (worst of four outputs) | 73 s |
| SmolVLA, one denoising step, 3 cameras of 512 x 512 | 3,303 | 1,269,096,759 | 3.8e-6 | 178 s |

The rule for a whole model is 1e-4. One input per model was compared. The times are those of a reference that
keeps a fixed order of every sum; it is not made to be fast. The first three were taken before matrix products were
computed by rows, the fourth after.

    target/release/dyne-onnx-run exported/resnet18/model.onnx --graph --input exported/resnet18/input_0.pb \
        --expect exported/resnet18/expected_output_0.pb --rtol 1e-4 --atol 1e-4

ResNet-18 and DistilBERT ran as they were. Depth Anything 3 small needed: arithmetic (`Add`, `Sub`, `Mul`, `Div`)
and `Where` on whole numbers stored in the model; `Resize` with `mode = cubic`, which it applies to its position
embedding, that is, to weights alone; and, for a training step, `Clip`. None of the exported models uses an
`Einsum` with `...` or a `ConvTranspose` with `auto_pad`, and these stay refused.

SmolVLA needed whole numbers computed at run time (`Add`, `Sub`, `CumSum`, `ReduceSum`, `ReduceMin`: token positions
counted from the mask). The model computes the embedding of its time step in 64 bits; Dyne computes a model in one
format, that of its inputs and weights, so here in 32 bits, and names the nodes that ask for the other one.

GraphCast was run as a whole later (see the notes above). First a cut was run, which is NOT the published model:
a 10 degree grid, mesh level 2 and 2 of the 16 rounds, with the published weights (which do not depend on the grid or the mesh). Against JAX 0.12.1 its largest
difference is 1.5e-5 (362 computing nodes, 14.6 million points). It needed operators that compute from stored
tensors alone: the fixed geometry of the mesh, embedded by the network. The weights and the files made from them
were deleted after the run.

The coupling graph of the whole models, with one unit per token or image row (reading included):

| model | units | couplings | time | highest memory |
|---|---:|---:|---:|---:|
| ResNet-18, along the image rows | 837 | 2,377 | 3 s | 125 MiB |
| DistilBERT SST-2, 16 tokens, along the tokens | 1,314 | 6,498 | 2 s | 19 MiB |
| Depth Anything 3 small, along the image rows | 3,461 | 11,963 | 14 s | 325 MiB |

`dyne partition` of the whole SmolVLA over four devices of 16 GB: 17,595 units, 433 s (with other programs running),
at most 1,142 MiB. The split run of that plan on the exported inputs has the bits of one device and held at most
747 MiB, in one process for all four devices.

One training step of the whole SmolVLA (batch 1, plain gradient descent) was run on one device: 754 s, at most 4,054 MiB.
It keeps few values: `--recompute 16` lets the step compute them again, in 16 segments, when the backward pass needs them.
By count a step needs, with the weights (1.57 GB) and their gradients (as much):

| | values and error terms at the fullest moment | all together |
|---|---:|---:|
| every value the backward pass reads is kept | 11.1 GB | 14.3 GB |
| `--recompute 4` | 3.6 GB | 6.7 GB |
| `--recompute 8` | 1.9 GB | 5.0 GB |
| `--recompute 16` | 0.9 GB | 4.1 GB |

The same step split over four devices (`dyne train --devices` with four devices of 16 GB, `--recompute 16
--verify-single`, the exported inputs, targets drawn from a seed) has the bits of one device: loss, gradients and updated
parameters. Making the split and running both steps took 49 minutes and at most 6,551 MiB, in one process for all four
devices. **The price of the exact bits is traffic:** the parts send each other 1.4 GB forward and 1.09 TB of gradient terms
in one step, because every term is sent by itself and added in the order of one device. Over a real network such a step is
not practical.

With `--train-guarantee deterministic` every device adds up its own terms for a number and sends one sum. The same step then
sends 1.27 GB forward and 1.26 GB of sums back, on every interface what the plan says. A second split run gave the same bits.
From the step on one device the loss does not differ and the updated parameters differ by 3.5e-11 (relative L2, at the
small rate of 0.0001, with which the parameters hardly move). Making the split and running the three steps took 52 minutes
and at most 10,029 MiB in one process.

With `--weights-on-disk` the same command held at most 2,415 MiB, and ended with the same parameters, bit for bit. The one
process stands for all four devices; each parameter is in memory only while an operator needs it, and the updated ones go
to a file of 1.6 GB beside the output directory, removed at the end (a run that is interrupted leaves it). It took 60 minutes, with other programs
running.

In the run on one device the targets were the model's own outputs, each moved by 0.125: the run shows that a step fits and is finite, not that the
model learns. That computing values again gives the same bits is checked on Depth Anything 3 small and on small models; the
step of SmolVLA that keeps every value does not fit the computer used (15 GiB).

### Which stored numbers are trained

An ONNX file does not say which of its stored numbers were learned. Without more information a training step updates all of
them, which in GraphCast includes the features of the mesh. The export scripts therefore write `parameters.txt`, the names
of the original model's parameters in the graph, and `--parameters parameters.txt` trains only those
(`python/dyne_export/parameters.py`). A tensor that the exporter renamed or stored turned round is found by its bytes.
For a model that is exported already, `python -m dyne_export.parameters` makes the list from the original's weights.

| | learned, in the graph | other stored floating-point numbers | the original's parameters that are not in the graph |
|---|---:|---:|---|
| ResNet-18 | 62 tensors, 11,689,512 | none but the statistics of the normalisations | none |
| DistilBERT SST-2 | 104 tensors, 66,955,010 | none | none |
| Depth Anything 3 small | 277 tensors, 25,652,971 | 3 tensors, 526,464 | 160: an auxiliary head and the encoder of given cameras, whose results are not used, and the position embedding and the camera token, of which the exporter stored parts already computed (the 3 other tensors) |
| SmolVLA | 460 tensors, 393,496,416 | none | 8: most of the last language layer, the last normalisation and the output head, which the action does not use |

The first two were checked against the known sizes of the models, the other two against the published checkpoints. The lists
of GraphCast and pi0 have not been made yet: their scripts are changed in the same way and were not run.
**Two limits for real training:** a parameter that the exporter computed with ahead of time (the position embedding of Depth
Anything 3) stays as it is; and in SmolVLA 32 normalisation weights of the action part were all ones, like a 33rd, so the
exporter kept one tensor for all of them, and trained they stay equal. `export.json` names such parameters.

## The official tests of single operators, divided

Added 2027-01-02 (issue #648). `scripts/onnx_node_split.py` takes the ONNX project's tests of single nodes (onnx 1.24.0, without the rewritten
"_expanded" ones) through `dyne partition` and `dyne run --verify-single` on two devices, for every operator that `dyne-onnx-ops --supported`
lists. The result of every case is in `scripts/onnx_node_split.txt`, and the regression compares with it.

| of 554 cases of 65 operators | cases |
|---|---:|
| pass as they are | 244 |
| pass with their settings stored in the model | 110 |
| stop with an error | 200 |
| give a wrong value, or other bits than one device | 0 |

All 354 that pass have a part on each of the two devices. In 107 of them the devices exchange values; in the others every element is computed from elements
on the same device. Every one of the 65 operators passes in at least one case.

**What has to be stored in the model.** Axes, shapes, sizes, indices, and the limits of `Clip` and the scales of `Resize`, have to be constants of the
model (initializers), not inputs: the division needs to know which element reads which. Exported models mostly have them so. In the official tests they are
inputs, so `Expand`, `Gather`, `ReduceMean`, `ReduceSum`, `ReduceSumSquare`, `Reshape`, `Resize`, `ScatterND`, `Slice`, `Squeeze` and `Unsqueeze` never
pass there as they are (mostly `E_DYNAMIC_SHAPE`). `Constant`, `ConstantOfShape` and `Range` make constants: a model of nothing else has
nothing to divide ("the coupling graph has no unit"), and with an `Add` to an input they pass.

**What stops.** 143 cases for a number type other than the ones Dyne computes in (8-, 16- and 4-bit floating point, unsigned and short whole numbers, text); the others
for a form that is not read, which the error names, such as `antialias` of a `Resize`, a `Gemm` of more than two dimensions, `ScatterND` with `min`, `max` or `mean`, or
`auto_pad` of a `ConvTranspose`.

Training was not tried with these tests.

## Reproducing

```
cd python
python -m dyne_export.resnet18 --source resnet18-v1-7.onnx --out exported/resnet18
python -m dyne_export.distilbert --source model.onnx --out exported/distilbert --tokens 16
python -m dyne_export.depth_anything_3 --code-src Depth-Anything-3/src --config config.json \
    --weights model.safetensors --out exported/da3-small
python -m dyne_export.graphcast --code graphcast --checkpoint params.npz --example example.nc \
    --stats stats --out exported/graphcast
python -m dyne_export.smolvla --checkpoint smolvla_base --out exported/smolvla
python -m dyne_export.pi0 --checkpoint pi0_base --out exported/pi0 --check-piece-gib 2
python -m dyne_export.table "ResNet-18=exported/resnet18/export.json" \
    "DistilBERT SST-2=exported/distilbert/export.json" "Depth Anything 3 small=exported/da3-small/export.json" \
    "GraphCast 1 degree=exported/graphcast/export.json" "SmolVLA=exported/smolvla/export.json" \
    "pi0=exported/pi0/export.json"
```

Tools used here: Python 3.13.18, onnx 1.24.0, onnxruntime 1.29.0, numpy 2.5.5 (2.2.6 with torch 2.8.0);
for Depth Anything 3: torch 2.8.0+cpu, omegaconf 2.4.0, safetensors 0.8.0, einops 0.8.2, addict 2.4.0;
for GraphCast: Python 3.12, jax 0.12.1, dm-haiku 0.0.17, jax2onnx 0.23.0, xarray 2024.11.0, pandas 2.2.3;
for SmolVLA and pi0: Python 3.12, torch 2.12.1+cpu, lerobot 0.7.1, transformers 5.22.2, accelerate 1.16.0.

## Observed: `ScatterND` with a reduction in ONNX Runtime with several threads

Seen on 2026-12-29 while GraphCast (18 such nodes) was measured: the same input gave other outputs every time. The
smallest reproduction made here is one node: `data` zeros of shape [N, W], constant `indices` of shape [E, 1] drawn at random
from 0 to N-1, `updates` of shape [E, W] drawn from 0.5 to 1.5, 32-bit floats, opset 18, CPU execution provider, on 4 cores.
"Wrong" means more than 0.1 % of the largest value away from the result with one thread.

| ONNX Runtime | operator, reduction | E x W into N | threads | wrong runs | largest error | largest value |
|---|---|---|---:|---:|---:|---:|
| 1.29.0 | `ScatterND`, add | 325,000 x 64 into 10,242 | 1 | 0 of 20 | 0 | 61 |
| 1.29.0 | `ScatterND`, add | 325,000 x 64 into 10,242 | 2 | 20 of 20 | 5.0 | 61 |
| 1.29.0 | `ScatterND`, add | 325,000 x 64 into 10,242 | 4 | 20 of 20 | 34 | 61 |
| 1.32.0 | `ScatterND`, add | 325,000 x 64 into 10,242 | 2 | 20 of 20 | 9.9 | 61 |
| 1.32.0 | `ScatterND`, add | 325,000 x 64 into 10,242 | 4 | 20 of 20 | 29 | 61 |
| 1.29.0 | `ScatterND`, add | 10,000 x 64 into 1,000 | 4 | 17 of 50 | 3.0 | 27 |
| 1.29.0 | `ScatterND`, add | 1,000 x 64 into 100 | 4 | 0 of 50 | 0 | 22 |
| 1.29.0 | `ScatterND`, mul | 100,000 x 64 into 1,000 | 4 | 50 of 50 | 0.11 | 1.1 |
| 1.29.0 | `ScatterND`, max | 100,000 x 64 into 1,000 | 4 | 31 of 50 | 0.23 | 1.5 |
| 1.29.0 | `ScatterElements`, add, mul, max | 100,000 x 64 into 1,000 | 4 | 0 of 50 each | 0 | |

- With one thread the result agrees with NumPy in 64 bits to the rounding of 32 bits.
- Wrong sums were always too small, as if terms were lost when two threads add into one row. That is a reading of the
  figures; the code of ONNX Runtime was not examined, and nothing was reported to the project.
- On a larger node of the same kind (W = 512, 1.29.0) the option `use_deterministic_compute` did not change it.
- `min` was not tested in a way that says anything. Other execution providers and versions were not tested.
- In GraphCast, `ScatterElements` in place of the 18 nodes gives, with 4 threads, the bits of the original with one thread.

The references in this repository (`dyne_export.common`, `dyne_export.reference`) use one thread and are not affected.
