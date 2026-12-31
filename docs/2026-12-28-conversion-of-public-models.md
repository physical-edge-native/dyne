# Public models converted into small models that talk only to their neighbours

Status: 2026-12-29. GraphCast as a whole is converted with its trained weights and agrees with the original computed
in 64 bits within the rule on all six real inputs (first section). Depth Anything 3 small keeps its weights too, exactly or
with far tokens as means, and SmolVLA is divided by roles. The conversions by
training that follow it are not usable in place of their originals. Depth Anything 3 small, one denoising step each of SmolVLA and pi0, and the mesh processor of
GraphCast (not the whole of GraphCast) were converted by training.
Written by an AI assistant (Claude Code) for issue #561.

## GraphCast as a whole, with its weights kept

GraphCast is message passing over constant lists of edges. Such a model needs no training to be divided
(`--convert-mode inherit`, `dyne_split::sn::inherit`): the weights and formulas stay, and only who computes what
changes. The places are its 65,160 grid points and 10,242 mesh vertices. A small model updates its own vertices and
computes the edges into them, in the encoder, in all 16 rounds and in the decoder, and gets the vertices across
its interfaces from its neighbours. A grid point is on the device of its nearest mesh vertex. The global model
computes the 1,260 edges of the three coarsest levels of the mesh: in every round it receives the values of their
162 vertices as they are, and returns the sums, which the small models add to their own before they update.

Published weights (1 degree, 13 levels, mesh 2to5), 4 devices. The rule is `|got - expected| <= 1e-4 (1 + |expected|)`
for each of 5,408,280 values, where "expected" is the original with every value and sum in 64 bits (JAX, one device).
The difference from the original in ONNX Runtime 1.29.0 (32 bits, one device, one thread) is recorded beside it.
Six real ERA5 states of January 2022, close in time to each other. The table gives the largest
`|got - expected| / (1 + |expected|)`; the rule is about the column "Dyne against 64 bits".

| input | Dyne against ONNX Runtime | Dyne against 64 bits | ONNX Runtime against 64 bits |
|---|---:|---:|---:|
| the published one-step example (the one the export was checked on) | 2.4e-5 | 3.9e-6 | 2.4e-5 |
| four-step example, window 1 | 4.4e-5 | 1.5e-5 | 4.1e-5 |
| four-step example, window 3 | 3.5e-5 | 1.3e-5 | 2.7e-5 |
| twelve-step example, window 5 | 7.0e-5 | 1.1e-5 | 5.9e-5 |
| twelve-step example, window 8 | 2.6e-5 | 9.3e-6 | 2.5e-5 |
| twelve-step example, window 11 | **1.13e-4** (1 value outside) | 1.1e-5 | 1.11e-4 |

The six inputs were run on two device maps, four devices that all talk to each other and four in a line; the figures
are the same to the digits shown. **The rule is met on all six inputs**, with the largest difference 1.5e-5. The
reference was settled after the figures were known: until 2026-12-29 it was ONNX Runtime, and against it one value of
the last input is outside the rule. That value is ONNX Runtime's own rounding error (its distance from the 64-bit result
there is 1.11e-4), and on all six inputs the converted model is closer to the 64-bit result than ONNX Runtime is. The
maintainer chose the 64-bit result as the reference, with the difference from ONNX Runtime beside it.

An earlier version, which added up in 32 bits, failed by its own error: 1.11e-4 from the 64-bit result on window 1.
Rounding errors of long sums grow over 16 rounds; every sum is now taken in 64 bits and rounded once.

Kind `structure_native`, all four conditions true; `dyne verify` accepts both directories. Bytes of one inference over
the networks:

| device map | between small models | to the global model | back from it |
|---|---:|---:|---:|
| four devices that all talk to each other | 37.9 MB | 3.9 MB | 3.9 MB |
| four devices in a line | 49.8 MB | 4.1 MB | 4.1 MB |

The small model on the global model's own device exchanges with it without a network, which is not counted. Earlier
versions of this page said 5.3 MB each way to and from the global model: that was counted wrongly, with the exchange on
that device in it. The plans of the conversions by training below, and the statistics of all runs, said 0 bytes for
the global model until the same correction; no figure of theirs is quoted here. A cut of
the vertices by their numbers would send 534 MB between the small models. An inference took about 4 minutes on four
cores; making the plan took 5 s.

```text
python -m dyne_export.graphcast … --out exported/graphcast       # also writes places.txt
dyne partition exported/graphcast/model.onnx --devices 4 --ai-mode structure-native --representatives 162 \
    --places-file exported/graphcast/places.txt -o out/
dyne run out/ --inputs exported/graphcast --verify-single
```

With fewer exchanges and 16-bit numbers the traffic falls to 10.3 MB, at a price in accuracy: see
`2026-12-29-graphcast-exchange-and-accuracy.md`.

What this does not show: the devices were threads of one computer, each holding only its own rows and exchanging
messages; no separate machines were used. The result agrees within a tolerance and not bit for bit, because the edges
into a vertex are added up in another order. The lists of edges come from the ONNX file; the positions of the vertices
and the number of coarse ones are declared. A model with attention between all its tokens is not of this form.
A model converted in this way cannot change its neighbours while it runs: when a device or a link is lost, its edges
would have to be divided again between the small models and the global one, which is not built; `dyne run --runtime`
refuses it. (Other conversions can: see "While devices change" below.) The weights are published for non-commercial use: neither they nor the converted directory are passed on.

# Conversions by training

The conversion (`dyne_split::sn`) replaces a model by small models, one per device, that read the values of
neighbouring places only, plus one global model that reads a summary of at most eight numbers per small model
and returns one correction to each. This page records what happened when the original was a published model.

**What was checked.** That the procedure runs to the end on the real model's values; that the result meets the
four conditions of the kind `structure_native`; that it runs split. No accuracy was required (`--metric-threshold
none`): the values below are recorded, not passed. **None of these converted models is usable in place of its
original: a simple baseline does as well or better.**

## How

The original runs outside Dyne and is known to the conversion through recorded pairs of its inputs and outputs.
No model, weights or pairs are in this repository.

```text
python -m dyne_export.depth_anything_3 … --out exported/da3-small          # also writes elements.txt
python -m dyne_export.pairs --model exported/da3-small/model.onnx --images A --held-out-images B --out pairs.npy
dyne partition exported/da3-small/model.onnx --devices 4 --ai-mode structure-native --places 16x16 \
    --elements-file exported/da3-small/elements.txt --data pairs.npy --metric-threshold none --max-steps 50 -o out/

python -m dyne_export.graphcast_processor … --out gcp
cargo run --release -p dyne-split --example convert_recorded -- --devices 8 --places-file gcp/mesh_places.txt \
    --elements-file gcp/elements.txt --data gcp/pairs.npy --metric-threshold none --max-steps 110 --batch 1
```

The measure is `1 - |converted - original| / |original|` (Euclidean norms) over the last eighth of the pairs, which
training never reads. Next to it stand answers that need no model of the input: every output's mean over the
training pairs ("constant"), and for the weather the output of the pair before.

## Depth Anything 3 small, with its weights kept

A Transformer whose tokens have places, such as the patches of a picture, can keep its weights too
(`--convert-mode inherit`, `dyne_split::sn::attention`). In each of its 12 Attentions a part's tokens refer in full to
the part's own tokens, to those of other parts at most `--halo` steps away and to the class or camera token, which the
global model holds. Everything farther away they see as means over `--pool` by `--pool` patches: every part sends its
means, and the global model computes their keys and values with the original weights and returns them. A token inside the
halo is not in a mean, and the logarithm of the number of tokens in a mean is added to its score. The convolutions
behind the Transformer are computed as before and get what they need from the part beside. Nothing is trained.

```
dyne partition models/da3-small/model.onnx --ai-mode structure-native --convert-mode inherit --places 16x16 \
    --elements-file elements.txt --neighbors radius:1.5 --devices 4 --halo 1 --pool 4 --data held-out.npy -o out/
```

224 by 224 pixels, 256 patches, 4 devices with a quarter of the picture each. The measure is 1 minus the relative L2
distance from the original's recorded outputs (ONNX Runtime) on the 8 crops of 2 photographs that were set aside. The
model has four outputs of different units: "all" divides every output by its standard deviation first. Megabytes (10^6 bytes) of
one picture over the networks; the global model is on the device of part 0, whose exchange with it is not counted.

| halo | pool | between small models | to the global model | back | together | all | depth | confidence | extrinsics | intrinsics |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1.36 | 3.54 | 21.34 | 26.25 | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) |
| 0 | 2 | 1.36 | 0.88 | 5.42 | 7.67 | 0.937 | 0.965 | 0.857 | 0.999 | 0.938 |
| 0 | 4 | 1.36 | 0.22 | 1.44 | 3.02 | 0.898 | 0.940 | 0.775 | 0.999 | 0.912 |
| 0 | 8 | 1.36 | 0.06 | 0.44 | 1.86 | 0.875 | 0.933 | 0.716 | 0.998 | 0.927 |
| 1 | 1 | 2.62 | 3.54 | 19.46 | 25.62 | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) |
| 1 | 2 | 2.62 | 1.38 | 5.42 | 9.42 | 0.941 | 0.966 | 0.869 | 0.999 | 0.946 |
| 1 | 4 | 2.62 | 0.50 | 1.44 | 4.55 | 0.903 | 0.952 | 0.774 | 0.999 | 0.925 |
| 1 | 8 | 2.62 | 0.22 | 0.44 | 3.28 | 0.877 | 0.940 | 0.712 | 0.998 | 0.932 |
| 2 | 1 | 4.02 | 3.54 | 17.36 | 24.92 | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) | 1 (within 1e-4) |
| 2 | 2 | 4.02 | 0.88 | 4.42 | 9.33 | 0.943 | 0.969 | 0.872 | 0.999 | 0.946 |
| 2 | 4 | 4.02 | 0.50 | 1.44 | 5.95 | 0.908 | 0.954 | 0.787 | 0.999 | 0.925 |
| 2 | 8 | 4.02 | 0.22 | 0.44 | 4.68 | 0.887 | 0.949 | 0.733 | 0.998 | 0.934 |
| 4 | 2 | 7.26 | 0.88 | 3.21 | 11.35 | 0.952 | 0.975 | 0.889 | 0.999 | 0.954 |
| 4 | 4 | 7.26 | 0.22 | 0.88 | 8.37 | 0.920 | 0.960 | 0.814 | 0.999 | 0.940 |
| 4 | 8 | 7.26 | 0.22 | 0.44 | 7.92 | 0.914 | 0.960 | 0.798 | 0.999 | 0.950 |
| | | | | | | | | | | |
| baseline: a constant (mean over the 56 other crops) | | | | | | 0.705 | 0.738 | 0.560 | 0.999 | 0.892 |
| baseline: the mean picture of the 56 other crops | | | | | | 0.651 | 0.668 | 0.566 | 0.999 | 0.892 |
| baseline: the output for the crop before | | | | | | 0.705 | 0.705 | 0.704 | 0.999 | 0.854 |

- **`pool` = 1 is the check of the method**: nothing is lost, and the result must agree with the original within
  1e-4 (1 + |expected|). It does for the halos 0, 1 and 2 on all 8 crops and all four outputs: the largest difference is
  8.2e-6 from the original run by Dyne on one device and 8.6e-6 from its recorded outputs (ONNX Runtime).
- **Measured again on 100 other photographs, the conversion does clearly worse** (`docs/2026-12-29-depth-anything-3-on-photographs.md`):
  for example 0.880 instead of 0.952 in depth at halo 1, `pool` 4. Those are the figures to quote; what follows is about this table only.
- With larger groups the result is an approximation. It is neither passed nor failed here. Every row is above every
  baseline in depth and in "all". The cheapest row, halo 0 with `pool` = 8, loses 7 % of the depth against the original.
  **The confidence at `pool` = 8 is near its baseline** "the crop before" (0.712 to 0.798 against 0.704), and the
  extrinsics say nothing: any constant reaches 0.999.
- From halo 0 to 4 at `pool` = 4 the depth goes from 0.940 to 0.960 for 5.3 MB more; from `pool` = 4 to 2 at halo 0 it goes to 0.965
  for 4.6 MB more. (An earlier text concluded that means help more per byte than a wider halo. The 100 photographs do not
  support that: there both help about equally.)
- 1.36 MB of what the small models send each other is for the convolutions behind the Transformer; no setting changes it.
- Limits: 8 crops of 2 photographs, one model size, one division. Dyne ran all workers on one computer and counted the bytes;
  no run over a network was made, and time was not measured.

## SmolVLA divided by roles, with its weights kept

A vision-language-action model can be divided by what its parts are for (`--roles-file`, `dyne_split::sn::roles`): an
encoder beside every camera, the global model, and the action computation beside the robot. The file names the inputs;
which number belongs where follows from the model's graph.

```
encoder camera1 images 0 786432
encoder camera2 images 786432 786432
encoder camera3 images 1572864 786432
action x_t
action timestep
loop x_t v_t timestep 10
```

- An **encoder** computes what depends on its own picture alone. Its summary is the picture's 64 tokens of 960 numbers,
  245,760 bytes.
- The **global model** computes what depends on several pictures, the words or the robot's state: 16 layers of the language
  model. Its correction is what the action computation reads of it, the keys and values of all layers: 10,178,560 bytes.
- The **action computation** depends on the noisy action or the time. It is on one device, runs for every denoising step
  and sends nothing. Summaries and corrections are sent once per picture and instruction and used in all steps.

Nothing in the model changes, and every worker computes its own graph from what it is given and what it received. On one real
frame of an SO-100 arm (two camera pictures, the third slot filled with -1, the task's words) the result of all 10 steps
has the bits of the original run by Dyne on one device, which computes everything in every step. All workers ran on
one computer.

The kind is `distributed`: three of the four conditions of a structure-native plan hold, and "small models talk to
their neighbours" does not, because the encoders and the action computation do not talk to each other. Dividing the
action computation by joints would need training on a robot's data and was not done.

pi0 was divided in the same way later, its global model over two devices, and the time of every part was measured:
[pi0 divided by roles](2026-12-31-pi0-by-roles.md).

## While devices change

A model converted by training, or from the coefficients of a problem, can be used while devices are lost, come back or
join. This was tried on small generated models and heat problems, not on the public models of this page.

```text
dyne partition heat.toml --devices 4 --ai-mode structure-native --recovery rollback --checkpoint-interval 5 -o out/
dyne run out/ --runtime runtime.yaml --stats stats.json --verify-single
```

with the events to simulate in `runtime.yaml`:

```yaml
clock: mock
step_s: 0.05
events:
  - {step: 10, stop_device: node1}
  - {step: 25, start_device: node1}
```

The part of a lost device goes on, with its weights unchanged, on a device that has no part; without one it waits, its
neighbours use its last values, and the run reports `W_DEGRADED`. The neighbours are decided again for the devices that
are there. Nothing is trained. A model that reads its own outputs goes back to the last save, or to the first values when
nothing was saved. The comparison with one device is with the same model and the same neighbours at every step: it shows
that the split run computes what it should, not that a run with a waiting part is as accurate as one without. The run
writes what it observed into `resource.yaml`; `dyne verify` then says so and refuses, and the next run starts from
`device.yaml` again. The devices are simulated in one process.

## GraphCast, 1 degree: the processor on the mesh, by training (superseded by the first section)

GraphCast's inputs and outputs are per grid point; the mesh is inside, between an encoder and a decoder. The part
converted is the message passing on the mesh (16 steps): 10,242 vertices (places), 81,900 directed edges, 512
values in and 512 out per vertex. Encoder and decoder stay outside. The pairs are the real states at the two ends
for the 12 windows of one ERA5 example file (consecutive, 6 hours apart); 11 train, the last one is set aside.
Because it directly follows the training windows, the measure says little about other weather.

| answer | measure |
|---|---:|
| converted model, 8 devices, 110 steps of one pair | 0.344 |
| the output of the window before | 0.346 |
| constant | 0.276 |
| the input itself | 0.064 |

It took 8 minutes on one thread of a cloud machine; an earlier run with two pairs stayed under 1 GB of memory.
Kind `structure_native`, all four conditions true. The converted model does no better than repeating the output
of six hours before. One round of exchange reaches one edge, the original's 16 steps reach 16.

**This is not a conversion of GraphCast as a whole.** Its encoder and decoder pass messages between 65,160 grid
points and the mesh vertices. The conversion knows one kind of place, with the same numbers in and out at each; it
has no form for a step from one set of places to another.

The weights are published for non-commercial use: the pairs and the converted model are not passed on.

## Depth Anything 3 small, by training

One view of 224 x 224 pixels: 256 places (patches of 14 x 14 pixels), 588 values in and 392 out per place (depth
and confidence); the camera's 21 numbers have no place and come from the global model. Four devices. The pairs
are random crops: 5 images for training, 2 others for the pairs set aside.

| pairs (training + set aside) | steps of 16 pairs | all outputs | constant | depth | constant, depth |
|---|---:|---:|---:|---:|---:|
| 56 + 8 | 0 | 0.703 | 0.705 | 0.716 | 0.668 |
| 56 + 8 | 50 | 0.744 | 0.705 | 0.821 | 0.668 |
| 56 + 8 | 600 | 0.729 | 0.705 | 0.650 | 0.668 |
| 350 + 50 | 600 | 0.717 | 0.722 | 0.578 | 0.665 |

Kind `structure_native`, all four conditions true in every run. On images it has not seen, the converted model is
not reliably better than a constant: with longer training the depth gets worse (crops of five images are
probably too few to learn from; not examined). The table holds every run that was made with this setup; no row is a chosen best.

The camera's focal lengths are near 250 to 500 while depths are near 1, so they weigh heavily in the measure over all
outputs. That is why the example also reports groups of outputs (`--report`). In the first run the optimiser's
fixed step never reached such values; for recorded models the output layers now start at the training mean and
step in proportion to the deviation (`sn::train::OutputScale`).

## SmolVLA, by training: what a place can be

Read from the published configuration and the shapes of the weights (`lerobot/smolvla_base`, revision `5e8d12a6`):

- The action part works on 50 tokens, **one per time step**. Each is made from all 32 action values of that step
  (`action_in_proj` is 720 x 32). A joint is a component of every token, not a token.
- Of the 32 values, 6 are the robot's (the configuration's action and state have 6 numbers); 26 are padding.
- The words, their mask and the time of the denoising step have no place.

So "every action token belongs to a joint" does not describe this model. "Every action **value** belongs to a
joint" does, because a conversion sees only the model's inputs and outputs:

| element | place |
|---|---|
| `x_t[step, j]` and `v_t[step, j]`, all 50 steps, j < 6 | joint j |
| `state[j]`, j < 6 | joint j |
| the padding values of `x_t`, `state`, `v_t` | none |
| pixels of a camera image | the image patch (16 x 16 pixels) |
| `lang_tokens`, `lang_mask`, `timestep` | none: inputs of the global model |

What this means:

1. **The body is not in the checkpoint.** Which joint a number belongs to, and which joints are connected, must be
   declared by the user, for example from the robot's MJCF file.
2. **Places of different kinds.** A joint has 51 inputs and 50 outputs, an image patch 768 inputs and no output.
   With `--uneven-places` the conversion fills up the shorter places and gives every place a mark of its kind. The
   functions stay shared by both kinds. Without the option it stops with `E_BAD_INPUT`.
3. **The picture reaches the joints through summaries only.** No joint is a neighbour of an image patch, so what
   the cameras see arrives as at most eight averages per small model. That follows from the definition of the
   converted model, not from the code.

The other reading, places = the 50 time steps in a row, fits the tokens and needs no body, but then devices would
divide time, not the robot, and points 2 and 3 remain for the pictures.

### The conversion

The whole graph of `dyne_export.smolvla` (three images of 512 x 512 pixels, 48 words, one denoising step), checked
against PyTorch, on 8 devices: 3,072 patches and 6 joints. **The body was assumed**: six joints in a row, in the order
of the numbers. **The inputs are not a robot's**: crops of the photographs above, random words, normal random states
and actions (`dyne_export.smolvla_pairs`). 35 pairs train, 5 are set aside. 50 steps of 4 pairs, 6 minutes on one
thread, while other work ran.

| answer | the joints' velocities | the padding's | all outputs |
|---|---:|---:|---:|
| converted model | 0.129 | -0.034 | -0.013 |
| constant | 0.017 | -0.012 | -0.008 |
| 1.41 times the noisy action (one number fitted on the training pairs) | 0.469 | | |

Kind `structure_native`, all four conditions true; the written directory runs split with the bits of one device.
**One fitted number does far better than the converted model.** The run shows that the procedure works on this
model, and nothing about its use for a robot.

```text
python -m dyne_export.smolvla_pairs --model exported/smolvla/model.onnx --out smolp --images A --held-out-images B \
    --joints 6 --body 0-1,1-2,2-3,3-4,4-5 --samples 40
cargo run --release -p dyne-split --example convert_recorded -- --devices 8 --places-file smolp/places.txt \
    --elements-file smolp/elements.txt --uneven-places --data smolp/pairs.npy --metric-threshold none \
    --max-steps 50 --batch 4 -o out/
```

The words are read as plain numbers (their position in the vocabulary), scaled by their deviation. A number says
nothing about a word's meaning, so the converted model cannot follow an instruction.

## pi0, by training

One denoising step of `lerobot/pi0_base` (revision `6e245399`, about 3.3 billion parameters), with places by the same
rule: 768 patches of 14 x 14 pixels in three images and 6 joints. Of the 32 state and action values the first six
were taken as joints, in a row; **the base model does not say what they are**. The same synthetic inputs as above.

The pairs are PyTorch's: 24 of them in under 6 minutes on a machine of 15 GB, with the weights mapped from the file.
The ONNX export of pi0 was not used here. It has been checked against PyTorch in seven pieces and not as a whole,
because ONNX Runtime needs more memory for that (`docs/2026-12-28-public-model-operators.md`). 21 pairs train, 3 are set aside; 8 devices, 50 steps of 4 pairs, 34 seconds.

| answer | the joints' velocities | the padding's | all outputs |
|---|---:|---:|---:|
| converted model | 0.219 | -0.212 | -0.155 |
| constant | -0.025 | -0.039 | -0.037 |
| 1.57 times the noisy action (one number fitted on the training pairs) | 0.472 | | |

Kind `structure_native`, all four conditions true. The reading is SmolVLA's: the procedure runs to the end, one
fitted number does far better, and three pairs are too few for more than that.

```text
python -m dyne_export.smolvla_pairs --pi0-checkpoint pi0_base-dir --out pi0p --images A --held-out-images B \
    --joints 6 --body 0-1,1-2,2-3,3-4,4-5 --samples 24
```

The weights come under the terms of their base model (licence tag `gemma`); neither they nor the pairs are passed on.

## Limits

- One round of exchange, weights shared by all places, a trained part of one hidden layer of 32: the defaults.
- `dyne run` runs a converted directory split, one thread per small model with its own files (`sn::run`). All four
  models above ran so, with the bits of the same converted model on one device: GraphCast's processor, Depth Anything
  3 and SmolVLA on one input of the real model (SmolVLA also after a shorter conversion by `dyne partition` from its ONNX file), pi0 on
  random numbers. One device means the same converted model, not the original.
- Dyne does not read the exported GraphCast processor as a graph of operators (a `Mul` of stored values only); the
  conversion does not need that.
- Few, related samples in every case. No statement about quality on other inputs follows.
