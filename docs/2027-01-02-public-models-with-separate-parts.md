# Four public models, every part computed by itself

Written by an AI assistant (Claude Code), 2027-01-02. Part of [#636](https://github.com/physical-edge-native/dyne/issues/636).

Until [#673](https://github.com/physical-edge-native/dyne/pull/673), a divided run of an ONNX model was one computation
that counted what the parts would send, so its comparison with one device could not fail. Since then, in `dyne run`
of a model whose operators are all Dyne's own, every part is a thread with its own values and those it was sent as
messages. This page lists the public models that were run in that way.

| Model | Parts | Inference | One training step | Dyne |
|---|---|---|---|---|
| ResNet-18 | 4 | the bits of one device | the bits of one device | c78ac552 |
| DistilBERT SST-2 (16 tokens) | 4 | the bits of one device | the bits of one device | c78ac552 |
| Depth Anything 3 Small | 4 | the bits of one device | the bits of one device | c78ac552 |
| SmolVLA (one denoising step) | 4 | the bits of one device | not run | c78ac552 |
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
`every step was taken again by every part by itself, with its own and received numbers, and compared`. The inference runs
printed `4 parts ran 1 step, each by itself with its own and received values`.

The seeds and the rate are the defaults (inputs of seed 1, targets of seed 2, rate 1/100). No `--parameters` was given,
so the training step updated every stored tensor of floating-point numbers. The export scripts are those of
`python/dyne_export` with their default settings (DistilBERT without `--fold-constants`). The files:

| Model | SHA-256 of `model.onnx` |
|---|---|
| ResNet-18 | `70cca240da5ea1169cfab3bba20fe8a71166c37b6ffce3d99c9ec6fa5dad5e34` |
| DistilBERT | `c08dddc7ad2c064f78024b4c363033eca4c681fa65a619924da1d5cc99005f94` |
| Depth Anything 3 Small | `46443d3c7a0d596ee575c55a4c28c89857d1921a2214fad725cacd978e113ebb` |
| SmolVLA | `0e62acef83233cdc772763c5c478c1e55b28b67c27ff888487b13a144be483c9` |

Another export of the same model can be another file and then gives other values: a second file of Depth Anything 3 Small
did.

All seven runs on c78ac552, one run each (rustc 1.100.1, a computer with 15 GB of memory). The release v0.3.0 adds only
texts and one line of a test to this commit: the program is the same. On bd61ae5a, earlier the same day, all seven gave the
same hashes.

| Run | SHA-256 of the final values (training: of the parameters) | Time | Memory |
|---|---|---:|---:|
| ResNet-18, inference | `5c537779afab2ef992daf0dd78e0ca0df4b2f7a806d9c66e22911e03870544e9` | 1.3 s | 368 MiB |
| ResNet-18, training step | `075f66cb9e81f56861bbe194938b65cf899da601dcf979ad792d353e29619ca2` | 78 s | 1376 MiB |
| DistilBERT, inference | `04d905110c02946791f669e70545adbefedab968e2609b7e897d616cd45a20d3` | 0.8 s | 64 MiB |
| DistilBERT, training step | `6a4c2f382a278e35f7d345620784121c71ac9686805f2105e72b63871a2fa816` | 48 s | 2144 MiB |
| Depth Anything 3 Small, inference | `12a8488218bbb81221c896f68005d857a8d6e9cc9f4a7d33a4c26049c49dd9e7` | 15 s | 250 MiB |
| Depth Anything 3 Small, training step | `fc88f8367fbc3bb714ed3a51c5c32eb7480389bad0ed4a559198a67140921881` | 366 s | 2350 MiB |
| SmolVLA, inference | `55ea2ffef6bedc105046a5893ee14831a87ef7d29505c82eaea286eabf2022df` | 370 s | 811 MiB |

The times contain the comparison with one device. The
memory is the largest of the one process that held all parts. The runs of ResNet-18 and DistilBERT were also made by
the session that wrote this page, on another computer, and those of ResNet-18 by an independent check; the hashes were the same.

## Would a wrong run be noticed?

If the parts did not use what they receive, the comparison would say "yes" whatever the messages hold. So the first number
of every received message was altered (1.5 times itself plus 1), in a copy of the program made for this only (in the
functions `exchange` of `oprun/turns.rs` and `oprun/apart.rs`; the copy is not kept). All seven
runs then ended with an error: the result does not agree with one device. The same copy without the alteration gave the
bits of one device for the inference of ResNet-18.

## What this does not show

- No training step of SmolVLA was run.
- The inputs and the targets are random numbers. The runs check the split, not what the models are good for.
- "One device" is Dyne's own arithmetic. An error that the divided run and the run on one device share is not noticed.
- No network, no second computer and no GPU was involved.
- The training itself goes on with one computation; the step with separate parts is taken beside it and compared. The
  parameters are updated in one place.
- Which part sends which number comes from one table that is made for all parts together. The bytes of these runs are
  computed from that table, not counted when a message is sent. A wrong table would show through a wrong result only.
- It holds for the command `dyne`. The library functions `oprun::infer_split` and `oprun::sgd_step_split` are still one
  computation with a label for each device, as their documentation says.
