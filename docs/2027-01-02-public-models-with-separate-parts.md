# Four public models, every part computed by itself

Written by an AI assistant (Claude Code), 2027-01-02. Part of [#636](https://github.com/physical-edge-native/dyne/issues/636).

Until [#673](https://github.com/physical-edge-native/dyne/pull/673), a divided run of an ONNX model was one computation
that counted what the parts would send, so its comparison with one device could not fail. Since then every part is a
thread with its own values and those it was sent as messages. This page lists the public models that were run in that
way.

| Model | Parts | Inference | One training step | Dyne |
|---|---|---|---|---|
| ResNet-18 | 4 | the bits of one device | the bits of one device | bd61ae5a |
| DistilBERT SST-2 (16 tokens) | 4 | the bits of one device | the bits of one device | bd61ae5a |
| Depth Anything 3 Small | 4 | the bits of one device | the bits of one device | 4522815a |
| SmolVLA (one denoising step) | 4 | the bits of one device | not run | 4522815a |
| GraphCast, π0 | – | **not run in this way yet** | **not run in this way yet** | – |

The sources, revisions and export scripts of the models are in
[the list of public models](2026-12-28-public-model-operators.md); weights are not in this repository.

## What was run

On Linux with four CPU cores, in a release build, all parts in one process on one computer:

```
dyne partition model.onnx --nodes 4 --set parts=all --fallback-plans never -o out
dyne run out --verify-single
dyne partition model.onnx --nodes 4 --set parts=all --fallback-plans never --task train --train-guarantee bit_exact -o out-train
dyne run out-train --steps 1 --verify-single
```

DistilBERT was run with `--input-range attention_mask:1:1 --input-range input_ids:1:999`, SmolVLA with
`--input-range lang_tokens:1:999 --input-range lang_mask:1:1`. Each run ended with
`equal to one device bit for bit: yes`; the training steps (plain gradient descent, batch of 1) also with
`every step was taken again by every part by itself, with its own and received numbers, and compared`.

| Run | SHA-256 of the final values | Time |
|---|---|---|
| ResNet-18, inference | `5c537779…4544e9` | 1.3 s |
| ResNet-18, training step | `075f66cb…619ca2` | 82 s |
| DistilBERT, inference | `04d90511…5a20d3` | 0.9 s |
| DistilBERT, training step | `6a4c2f38…2fa816` | 49 s |
| Depth Anything 3 Small, inference | `12a84882…9dd9e7` | 15 s |
| Depth Anything 3 Small, training step | `fc88f836…921881` | 359 s |
| SmolVLA, inference | `55ea2ffe…2022df` | 367 s |

The first four runs were made for this page. The last three were made by another session of the AI assistant on
2027-01-01 and are copied from its output. The times contain the comparison with one device.

## What this does not show

- The inputs and the targets are random numbers. The runs check the split, not what the models are good for.
- "One device" is Dyne's own arithmetic. An error that the divided run and the run on one device share is not noticed.
- No network, no second computer and no GPU was involved.
- The training itself goes on with one computation; the step with separate parts is taken beside it and compared. The
  parameters are updated in one place.
- Which part sends which number comes from one table that is made for all parts together. The bytes of these runs are
  computed from that table, not counted when a message is sent. A wrong table would show through a wrong result only.
- It holds for the command `dyne`. The library functions `oprun::infer_split` and `oprun::sgd_step_split` are still one
  computation with a label for each device, as their documentation says.
