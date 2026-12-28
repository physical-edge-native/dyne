# Operators used by public models exported to ONNX

Status: in progress, 2026-12-28. Four of six models are counted; SmolVLA and pi0 follow.
Written by an AI assistant (Claude Code) for issue #561.

Dyne reads ONNX. Before Dyne's own operators are written, this table says which ONNX operators public models
actually use, so that the operators used by the most models come first (then those with the most
occurrences). The counts come from the export scripts in `python/dyne_export/` (each writes `export.json` with
them) and the table from `python -m dyne_export.table`. The counts cover the graph, its subgraphs and local
functions; none of the four models has a subgraph or a local function.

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

All four use 32-bit floating point for weights and 64-bit integers for indices and shapes (GraphCast also
32-bit integers).

## Operators by model

Sorted by the number of models that use the operator, then by occurrences.

| operator | ResNet-18 | DistilBERT SST-2 | Depth Anything 3 small | GraphCast 1 degree | models | occurrences |
|---|---:|---:|---:|---:|---:|---:|
| Add | 8 | 81 | 166 | 204 | 4 | 459 |
| Mul |  | 25 | 281 | 132 | 3 | 438 |
| Concat |  | 30 | 137 | 87 | 3 | 254 |
| Reshape |  | 30 | 115 | 107 | 3 | 252 |
| Unsqueeze |  | 37 | 121 | 84 | 3 | 242 |
| Div |  | 25 | 80 | 126 | 3 | 231 |
| MatMul |  | 48 | 73 | 86 | 3 | 207 |
| Gather |  | 16 | 150 | 36 | 3 | 202 |
| Sub |  | 13 | 20 | 126 | 3 | 159 |
| Cast |  | 6 | 107 | 42 | 3 | 155 |
| Where |  | 6 | 31 | 60 | 3 | 97 |
| Sqrt |  | 13 | 36 | 42 | 3 | 91 |
| Equal |  | 6 | 31 | 18 | 3 | 55 |
| Relu | 17 | 1 | 18 |  | 3 | 36 |
| Gemm | 1 | 2 | 5 |  | 3 | 8 |
| Constant |  | 115 | 1083 |  | 2 | 1198 |
| Slice |  | 1 | 139 |  | 2 | 140 |
| Shape |  | 19 | 66 |  | 2 | 85 |
| Transpose |  | 24 | 49 |  | 2 | 73 |
| ReduceMean |  | 26 |  | 42 | 2 | 68 |
| Expand |  | 6 | 47 |  | 2 | 53 |
| Conv | 20 |  | 31 |  | 2 | 51 |
| ReduceSum |  |  | 1 | 42 | 2 | 43 |
| Pow |  | 13 | 28 |  | 2 | 41 |
| ConstantOfShape |  |  | 31 | 6 | 2 | 37 |
| ScatterND |  |  | 6 | 18 | 2 | 24 |
| Erf |  | 6 | 12 |  | 2 | 18 |
| Softmax |  | 6 | 12 |  | 2 | 18 |
| LayerNormalization |  |  | 48 |  | 1 | 48 |
| Sigmoid |  |  |  | 43 | 1 | 43 |
| Greater |  |  |  | 42 | 1 | 42 |
| ReduceSumSquare |  |  |  | 42 | 1 | 42 |
| Neg |  |  | 35 |  | 1 | 35 |
| Reciprocal |  |  | 28 |  | 1 | 28 |
| Cos |  |  | 26 |  | 1 | 26 |
| Einsum |  |  | 26 |  | 1 | 26 |
| Sin |  |  | 26 |  | 1 | 26 |
| BatchNormalization | 20 |  |  |  | 1 | 20 |
| Max |  |  |  | 18 | 1 | 18 |
| Min |  |  |  | 18 | 1 | 18 |
| Resize |  |  | 6 |  | 1 | 6 |
| Squeeze |  |  | 5 |  | 1 | 5 |
| Range |  |  | 4 |  | 1 | 4 |
| Clip |  |  | 2 |  | 1 | 2 |
| ConvTranspose |  |  | 2 |  | 1 | 2 |
| Exp |  |  | 2 |  | 1 | 2 |
| Tan |  |  | 2 |  | 1 | 2 |
| Flatten | 1 |  |  |  | 1 | 1 |
| GlobalAveragePool | 1 |  |  |  | 1 | 1 |
| Identity |  |  | 1 |  | 1 | 1 |
| MaxPool | 1 |  |  |  | 1 | 1 |
| Split |  |  | 1 |  | 1 | 1 |
| **nodes** | 69 | 555 | 3090 | 1421 | | |
| **operator kinds** | 8 | 24 | 42 | 22 | | 52 |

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
  in `python/dyne_export/` has not been run again since it was adapted from the one that made these counts.
- **Batched `MatMul`.** In DistilBERT and Depth Anything 3 small, `MatMul` multiplies tensors of three and four
  dimensions (attention), not only matrices.

## Reproducing

```
cd python
python -m dyne_export.resnet18 --source resnet18-v1-7.onnx --out exported/resnet18
python -m dyne_export.distilbert --source model.onnx --out exported/distilbert --tokens 16
python -m dyne_export.depth_anything_3 --code-src Depth-Anything-3/src --config config.json \
    --weights model.safetensors --out exported/da3-small
python -m dyne_export.graphcast --code graphcast --checkpoint params.npz --example example.nc \
    --stats stats --out exported/graphcast
python -m dyne_export.table "ResNet-18=exported/resnet18/export.json" \
    "DistilBERT SST-2=exported/distilbert/export.json" "Depth Anything 3 small=exported/da3-small/export.json" \
    "GraphCast 1 degree=exported/graphcast/export.json"
```

Tools used here: Python 3.13.18, onnx 1.24.0, onnxruntime 1.29.0, numpy 2.5.5 (2.2.6 with torch 2.8.0);
for Depth Anything 3: torch 2.8.0+cpu, omegaconf 2.4.0, safetensors 0.8.0, einops 0.8.2, addict 2.4.0;
for GraphCast: Python 3.12, jax 0.12.1, dm-haiku 0.0.17, jax2onnx 0.23.0, xarray 2024.11.0, pandas 2.2.3.
