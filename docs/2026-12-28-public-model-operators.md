# Operators used by public models exported to ONNX

Status: in progress, 2026-12-28. Five of six models are counted; pi0 follows.
Written by an AI assistant (Claude Code) for issue #561.

Dyne reads ONNX. Before Dyne's own operators are written, this table says which ONNX operators public models
actually use, so that the operators used by the most models come first (then those with the most
occurrences). The counts come from the export scripts in `python/dyne_export/` (each writes `export.json` with
them) and the table from `python -m dyne_export.table`. The counts cover the graph, its subgraphs and local
functions; none of the five models has a subgraph or a local function.

No model and no weights are stored in this repository. Each model was downloaded from its publisher, exported
outside the repository, and checked: ONNX Runtime 1.29.0 (CPU, graph optimisations off, one thread) against the
original on one input, every element within `|got - expected| <= 1e-4 * (1 + |expected|)`. GraphCast's weights
are published for non-commercial use; they and the exported file were deleted after counting.

## The models

| model | source | how it was exported | input | opset | nodes | size |
|---|---|---|---|---:|---:|---|
| ResNet-18 | ONNX Model Zoo `resnet18-v1-7.onnx` (Hugging Face `onnxmodelzoo/legacy_models`, revision `2f03d3e5`), SHA-256 `4e8f8653…f52c` | published as ONNX; batch fixed to 1, weights moved to a separate file (`dyne_export.resnet18`) | `data` float32 [1, 3, 224, 224] | 8 | 69 | 46.8 MB, 11,699,112 parameters |
| DistilBERT SST-2 | Hugging Face `optimum/distilbert-base-uncased-finetuned-sst-2-english` `model.onnx` (revision `4fddcd23`), SHA-256 `d59a5577…c216` | published as ONNX (made by its publishers with PyTorch 1.10); inputs fixed to 1 x 16 tokens, weights moved to a separate file (`dyne_export.distilbert`) | `input_ids`, `attention_mask` int64 [1, 16] | 13 | 555 | 267.9 MB, 66,955,010 parameters |
| Depth Anything 3 small | Hugging Face `depth-anything/DA3-SMALL` (revision `e08cab65`), code `ByteDance-Seed/Depth-Anything-3` (commit `3d835ec1`) | `torch.onnx.export` (TorchScript-based, `dynamo=False`), torch 2.8.0 CPU (`dyne_export.depth_anything_3`) | `image` float32 [1, 1, 3, 224, 224] (one view, 16 x 16 patches) | 17 | 3090 | 105.3 MB, 26,179,435 parameters in the graph |
| GraphCast 1 degree | `GraphCast_small` (1.0 degree, 13 pressure levels, mesh 2to5) from the publisher's storage `dm_graphcast`, SHA-256 `e9438d8a…bc29`; code `google-deepmind/graphcast` tag `v0.1.1` (commit `97d1ad50`) | `jax2onnx.to_onnx` 0.23.0, jax 0.12.1, Python 3.12 (`dyne_export.graphcast`); one 6-hour step of the network; normalisation and the loop over steps stay outside | `grid_node_features` float32 [65160, 1, 183] | 18 | 1421 | 694.4 MB; 35,979,347 learned parameters |
| SmolVLA | Hugging Face `lerobot/smolvla_base` (revision `5e8d12a6`), code `lerobot` 0.7.1 | `torch.onnx.export` (TorchScript-based, `dynamo=False`), torch 2.12.1 CPU, Python 3.12 (`dyne_export.smolvla`); the prefix (3 camera images, language tokens, state) and ONE denoising step as one graph; the sampling loop stays outside | `images` float32 [1, 3, 3, 512, 512], `lang_tokens` int64 [1, 48], `lang_mask` bool [1, 48], `state` float32 [1, 32], `x_t` float32 [1, 50, 32], `timestep` float32 [1] | 17 | 12943 | 1598.2 MB; 393,496,416 parameters in the graph |

All five use 32-bit floating point for weights and 64-bit integers for indices and shapes (GraphCast also
32-bit integers; SmolVLA has a boolean input and boolean masks inside).

## Operators by model

Sorted by the number of models that use the operator, then by occurrences.

| operator | ResNet-18 | DistilBERT SST-2 | Depth Anything 3 small | GraphCast 1 degree | SmolVLA | models | occurrences |
|---|---:|---:|---:|---:|---:|---:|---:|
| Add | 8 | 81 | 166 | 204 | 585 | 5 | 1044 |
| Mul |  | 25 | 281 | 132 | 1356 | 4 | 1794 |
| Unsqueeze |  | 37 | 121 | 84 | 690 | 4 | 932 |
| MatMul |  | 48 | 73 | 86 | 576 | 4 | 783 |
| Reshape |  | 30 | 115 | 107 | 479 | 4 | 731 |
| Where |  | 6 | 31 | 60 | 614 | 4 | 711 |
| Cast |  | 6 | 107 | 42 | 489 | 4 | 644 |
| Equal |  | 6 | 31 | 18 | 511 | 4 | 566 |
| Concat |  | 30 | 137 | 87 | 293 | 4 | 547 |
| Div |  | 25 | 80 | 126 | 119 | 4 | 350 |
| Sub |  | 13 | 20 | 126 | 58 | 4 | 217 |
| Gather |  | 16 | 150 | 36 | 8 | 4 | 210 |
| Sqrt |  | 13 | 36 | 42 | 64 | 4 | 155 |
| Gemm | 1 | 2 | 5 |  | 1 | 4 | 9 |
| Constant |  | 115 | 1083 |  | 4347 | 3 | 5545 |
| Expand |  | 6 | 47 |  | 622 | 3 | 675 |
| ConstantOfShape |  |  | 31 | 6 | 514 | 3 | 551 |
| Transpose |  | 24 | 49 |  | 373 | 3 | 446 |
| Slice |  | 1 | 139 |  | 161 | 3 | 301 |
| Shape |  | 19 | 66 |  | 114 | 3 | 199 |
| Pow |  | 13 | 28 |  | 122 | 3 | 163 |
| ScatterND |  |  | 6 | 18 | 110 | 3 | 134 |
| ReduceMean |  | 26 |  | 42 | 64 | 3 | 132 |
| Softmax |  | 6 | 12 |  | 67 | 3 | 85 |
| Conv | 20 |  | 31 |  | 3 | 3 | 54 |
| ReduceSum |  |  | 1 | 42 | 1 | 3 | 44 |
| Relu | 17 | 1 | 18 |  |  | 3 | 36 |
| Identity |  |  | 1 |  | 178 | 2 | 179 |
| LayerNormalization |  |  | 48 |  | 75 | 2 | 123 |
| Reciprocal |  |  | 28 |  | 55 | 2 | 83 |
| Cos |  |  | 26 |  | 56 | 2 | 82 |
| Sin |  |  | 26 |  | 56 | 2 | 82 |
| Sigmoid |  |  |  | 43 | 32 | 2 | 75 |
| Split |  |  | 1 |  | 55 | 2 | 56 |
| Erf |  | 6 | 12 |  |  | 2 | 18 |
| Flatten | 1 |  |  |  | 3 | 2 | 4 |
| Greater |  |  |  | 42 |  | 1 | 42 |
| ReduceSumSquare |  |  |  | 42 |  | 1 | 42 |
| IsNaN |  |  |  |  | 36 | 1 | 36 |
| Tanh |  |  |  |  | 36 | 1 | 36 |
| Neg |  |  | 35 |  |  | 1 | 35 |
| Einsum |  |  | 26 |  |  | 1 | 26 |
| BatchNormalization | 20 |  |  |  |  | 1 | 20 |
| Max |  |  |  | 18 |  | 1 | 18 |
| Min |  |  |  | 18 |  | 1 | 18 |
| And |  |  |  |  | 10 | 1 | 10 |
| Resize |  |  | 6 |  |  | 1 | 6 |
| Squeeze |  |  | 5 |  |  | 1 | 5 |
| CumSum |  |  |  |  | 4 | 1 | 4 |
| Range |  |  | 4 |  |  | 1 | 4 |
| GreaterOrEqual |  |  |  |  | 3 | 1 | 3 |
| Clip |  |  | 2 |  |  | 1 | 2 |
| ConvTranspose |  |  | 2 |  |  | 1 | 2 |
| Exp |  |  | 2 |  |  | 1 | 2 |
| LessOrEqual |  |  |  |  | 2 | 1 | 2 |
| Tan |  |  | 2 |  |  | 1 | 2 |
| GlobalAveragePool | 1 |  |  |  |  | 1 | 1 |
| MaxPool | 1 |  |  |  |  | 1 | 1 |
| ReduceMin |  |  |  |  | 1 | 1 | 1 |
| **nodes** | 69 | 555 | 3090 | 1421 | 12943 | | |
| **operator kinds** | 8 | 24 | 42 | 22 | 41 | | 59 |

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
  (ERA5, 2022-01-01, normalised), largest absolute difference 1.2e-4 on values up to 49.7. The adapted script
  in `python/dyne_export/` has not been run again since it was adapted from the one that made these counts
  (the same holds for the SmolVLA script at the time of writing). The mesh has 10,242 vertices and 81,900
  directed edges (all six levels merged); the script writes it to `mesh_places.txt`.
- **SmolVLA.** The published checkpoint stores part of its weights in 16 bits (bfloat16); the script widens
  everything to 32 bits before the export. Two exporter defects are worked around in the script without
  changing a value: the patch positions of the vision encoder (written by the exporter as an invalid
  `ScatterND`) are a recorded constant for the fixed image size, and a `Cast` is put in front of `CumSum` on a
  boolean mask. The policy has 450,046,176 parameters; the parts this pass does not reach are not in the graph.
  Largest absolute difference to PyTorch 3.9e-6 on values up to 4.7. Most `Equal`, `Where`, `Expand`,
  `ConstantOfShape`, `Shape` and `Constant` nodes are mask and shape arithmetic left by tracing.
- **Batched `MatMul`.** In DistilBERT and Depth Anything 3 small, `MatMul` multiplies tensors of three and four
  dimensions (attention), not only matrices.

## The models run by Dyne on one device

Measured on 2026-12-28. Each exported file was read as Dyne's graph of operators and run on one device
(`dyne_split::oprun`, one thread), on the input the export was checked with. Expected values: the published ONNX
file in ONNX Runtime 1.29.0 (optimisations off, one thread) for the first two, PyTorch 2.8.0 for the third.

| model | computing nodes | points | largest `|got - expected| / (1 + |expected|)` | time |
|---|---:|---:|---:|---:|
| ResNet-18 | 48 | 2,836,456 | 3.3e-6 | 18 s |
| DistilBERT SST-2, 16 tokens | 272 | 775,362 | 4.4e-7 | 6 s |
| Depth Anything 3 small, 1 view, 224 x 224 | 949 | 30,625,685 | 5.2e-7 (worst of four outputs) | 73 s |

The rule for a whole model is 1e-4. One input per model was compared. The times are those of a reference that
computes element by element in a fixed order; it is not made to be fast.

    target/release/dyne-onnx-run exported/resnet18/model.onnx --graph --input exported/resnet18/input_0.pb \
        --expect exported/resnet18/expected_output_0.pb --rtol 1e-4 --atol 1e-4

ResNet-18 and DistilBERT ran as they were. Depth Anything 3 small needed: arithmetic (`Add`, `Sub`, `Mul`, `Div`)
and `Where` on whole numbers stored in the model; `Resize` with `mode = cubic`, which it applies to its position
embedding, that is, to weights alone; and, for a training step, `Clip`. None of the exported models uses an
`Einsum` with `...` or a `ConvTranspose` with `auto_pad`, and these stay refused.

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
python -m dyne_export.table "ResNet-18=exported/resnet18/export.json" \
    "DistilBERT SST-2=exported/distilbert/export.json" "Depth Anything 3 small=exported/da3-small/export.json" \
    "GraphCast 1 degree=exported/graphcast/export.json" "SmolVLA=exported/smolvla/export.json"
```

Tools used here: Python 3.13.18, onnx 1.24.0, onnxruntime 1.29.0, numpy 2.5.5 (2.2.6 with torch 2.8.0);
for Depth Anything 3: torch 2.8.0+cpu, omegaconf 2.4.0, safetensors 0.8.0, einops 0.8.2, addict 2.4.0;
for GraphCast: Python 3.12, jax 0.12.1, dm-haiku 0.0.17, jax2onnx 0.23.0, xarray 2024.11.0, pandas 2.2.3;
for SmolVLA: Python 3.12, torch 2.12.1+cpu, lerobot 0.7.1, transformers 5.22.2.
