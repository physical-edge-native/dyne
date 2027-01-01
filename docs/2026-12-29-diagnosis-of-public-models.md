# What four public models' outputs depend on, measured before a conversion

Status: 2026-12-29. Figures only: whether a model is suited to a conversion is not judged here.
Written by an AI assistant (Claude Code) for issue #561.

`dyne sn-diagnose` (`dyne_split::sn::diagnose`) changes inputs of a model a little and looks at the outputs. It trains
nothing. It measures

1. how much of the influence of a place's inputs stays within every distance on the graph of the places;
2. how many numbers sum up what a part's outputs take from far away: the singular values that make up 90, 95 and 99 % of
   the squares of its responses to the inputs outside the part and more than one step from it;
3. the share of the inputs that have no place.

A change has 0.1 times the standard deviation of its input tensor over all samples. All differences are taken at one real
sample.

## What was measured

| model | original run by | real inputs | samples; measured at | places | parts | seed | runs |
|---|---|---|---|---|---:|---:|---:|
| Depth Anything 3 small, one view of 224 x 224 | ONNX Runtime 1.29.0, 32 bits | random crops of 7 photographs, most of them sample pictures of scikit-image | 64; 0 | 256 patches in a grid | 4 | 0 | 577 |
| GraphCast, 1 degree, 13 levels | ONNX Runtime 1.29.0, 32 bits, `ScatterElements` in place of `ScatterND` (see Limits) | ERA5 states of January 2022 (the published examples) | 6; 0 | 10,242 mesh vertices, joined by the edges of the finest mesh, 40 of them changed; a grid point is with its nearest vertex | 4 | 0 | 201 |
| SmolVLA (`lerobot/smolvla_base`, `5e8d12a6`), one denoising step | PyTorch 2.12.1, 32 bits | an SO-100 arm: `lerobot/svla_so101_pickplace` (Apache-2.0, `f641879e`), 8 of 11,939 frames | 8; 0 and 3 | 6 joints in a row | 6 | 0 | 393 each |
| pi0 (`lerobot/pi0_base`, `6e245399`), one denoising step | PyTorch 2.12.1, 32 bits, weights mapped from the file | the same frames | 8; 0 and 3 | 6 joints in a row | 6 | 0 | 393 each |

**The two robot models.** The body is the SO-100: five joints and the gripper in a chain, each a place with its value of
the state and its value of the noisy action at all 50 steps. The pictures (two cameras), the words, the time of the
denoising step and the 26 values of every action step that only fill the model's width have no place. A sample has the
pictures, the state, the task's words and the next 50 actions of its frame, normalised with the dataset's own mean and
deviation, and a noisy action made from these and noise of the seed (time 0.5 in sample 0, 0.8 in sample 3). Words are
whole numbers and cannot be changed a little, so the rows of the embedding table are the input. The two models are base
models and were not fitted to this dataset. As a check that they get what they expect, the error of the velocity they
predict was compared with that of the answer zero: SmolVLA 0.976 against 1.172 (sample 0) and 0.971 against 1.584
(sample 3), pi0 0.448 against 1.172 (sample 0).

## 1. The share of influence within a distance

| model | sample | within 0 | 1 | 2 | 3 | 4 | 5 | to outputs without a place |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Depth Anything 3 small | 0 | 2.4 % | 7.4 % | 12.6 % | 17.6 % | 22.8 % | 27.8 % | (8.8 %) |
| GraphCast | 0 | 55.9 % | 79.1 % | 92.2 % | 97.1 % | 98.8 % | 99.4 % | (0 %) |
| SmolVLA | 0 | 86.5 % | 90.5 % | 93.8 % | 96.9 % | 99.9 % | 100.0 % | (0.8 %) |
| SmolVLA | 3 | 88.0 % | 93.9 % | 96.2 % | 99.0 % | 99.6 % | 100.0 % | (0.8 %) |
| pi0 | 0 | 98.6 % | 99.0 % | 99.7 % | 99.9 % | 100.0 % | 100.0 % | (0.1 %) |
| pi0 | 3 | 96.0 % | 97.2 % | 97.9 % | 99.5 % | 99.8 % | 100.0 % | (0.6 %) |

Depth Anything 3 reaches 58.6 % within distance 11. **GraphCast**, on the finest mesh (40 of its 10,242 vertices changed, each with
its grid points):

| within | 1 | 2 | 4 | 8 | 16 | 32 | 40 steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| share | 79.09 % | 92.21 % | 98.76 % | 99.66 % | 99.75 % | 99.85 % | 99.90 % |

In brackets: the share of the change that goes to outputs without a place (the camera's 21 numbers; the 26 filling
values), which is not in the shares.

## 2. Responses to far inputs

"Far" is what is outside the part and more than one step from it. The count of singular values cannot be larger than the
number of directions or of far inputs. "At least": the count is near the number of directions tried, so more may be needed.

| model | sample | columns | part | far inputs | share of its response | for 90 % | 95 % | 99 % |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Depth Anything 3 small | 0 | 64 random directions | 0 | 103488 | 43.2 % | 1 | 1 | 3 |
| Depth Anything 3 small | 0 | 64 random directions | 1 | 103488 | 42.9 % | 1 | 1 | 2 |
| Depth Anything 3 small | 0 | 64 random directions | 2 | 103488 | 50.3 % | 1 | 1 | 1 |
| Depth Anything 3 small | 0 | 64 random directions | 3 | 103488 | 81.0 % | 1 | 1 | 1 |
| GraphCast | 0 | 32 random directions | 0 | 8568975 | 0.8 % | at least 25 | at least 28 | at least 32 |
| GraphCast | 0 | 32 random directions | 1 | 8634123 | 1.0 % | at least 24 | at least 28 | at least 32 |
| GraphCast | 0 | 32 random directions | 2 | 8652972 | 1.0 % | at least 25 | at least 29 | at least 32 |
| GraphCast | 0 | 32 random directions | 3 | 8608137 | 1.0 % | at least 22 | at least 27 | at least 31 |
| SmolVLA | 0 | every input | 0 | 204 | 3.4 % | 3 | 4 | 18 |
| SmolVLA | 0 | every input | 1 | 153 | 25.1 % | 1 | 1 | 3 |
| SmolVLA | 0 | every input | 2 | 153 | 18.4 % | 1 | 1 | 2 |
| SmolVLA | 0 | every input | 3 | 153 | 18.6 % | 2 | 2 | 5 |
| SmolVLA | 0 | every input | 4 | 153 | 1.3 % | 2 | 3 | 16 |
| SmolVLA | 0 | every input | 5 | 204 | 1.1 % | 6 | 17 | 39 |
| SmolVLA | 3 | every input | 0 | 204 | 7.4 % | 3 | 5 | 23 |
| SmolVLA | 3 | every input | 1 | 153 | 1.0 % | 10 | 19 | 37 |
| SmolVLA | 3 | every input | 2 | 153 | 2.0 % | 7 | 15 | 35 |
| SmolVLA | 3 | every input | 3 | 153 | 5.4 % | 2 | 3 | 18 |
| SmolVLA | 3 | every input | 4 | 153 | 2.4 % | 3 | 5 | 28 |
| SmolVLA | 3 | every input | 5 | 204 | 18.2 % | 2 | 3 | 15 |
| pi0 | 0 | every input | 0 | 204 | 0.5 % | 2 | 3 | 5 |
| pi0 | 0 | every input | 1 | 153 | 0.8 % | 2 | 3 | 5 |
| pi0 | 0 | every input | 2 | 153 | 0.3 % | 2 | 3 | 5 |
| pi0 | 0 | every input | 3 | 153 | 1.2 % | 2 | 3 | 4 |
| pi0 | 0 | every input | 4 | 153 | 0.2 % | 2 | 4 | 8 |
| pi0 | 0 | every input | 5 | 204 | 0.4 % | 3 | 3 | 6 |
| pi0 | 3 | every input | 0 | 204 | 2.2 % | 1 | 1 | 2 |
| pi0 | 3 | every input | 1 | 153 | 1.4 % | 2 | 2 | 2 |
| pi0 | 3 | every input | 2 | 153 | 1.8 % | 2 | 2 | 2 |
| pi0 | 3 | every input | 3 | 153 | 2.2 % | 2 | 2 | 2 |
| pi0 | 3 | every input | 4 | 153 | 1.3 % | 2 | 2 | 3 |
| pi0 | 3 | every input | 5 | 204 | 3.1 % | 2 | 2 | 2 |

Of GraphCast's distant response one direction stands out (its singular value is about 4 times the next), and the others are of
nearly the same size. So the counts, 22 to 32 of 32 directions, mean "at least": the number that is really needed was not
found. What they sum up is 1 % of a part's response.

## What this says about fewer rounds in GraphCast, and what it does not

GraphCast exchanges messages on the mesh 16 times. A question is whether 8 or 4 times would do.

- **Reach is not what stands against it.** 98.8 % of the influence comes from within 4 steps of the finest mesh and 99.7 % from
  within 8. Four rounds reach 4 steps over the finest edges alone, and the mesh also has long edges, up to those of the
  icosahedron, that carry a message far in one round.
- **It does not say that 8 or 4 rounds are enough.** Sixteen rounds are also sixteen computations one after the other, and
  the figures say where a value comes from, not how much computation it needs.
- They describe the published model, not one that is trained again with fewer rounds.
- They are shares of squares of small, independent random changes, at one state, for one step of 6 hours, over all 83
  output values of a grid point together. A share of 1.2 % in squares is about 11 % in size. Changes that are alike over a wide area
  may reach farther, a single variable may behave differently, and over many steps influence spreads. None of this was measured.

## 3. Inputs without a place

The share of the change of all outputs: all inputs without a place changed at once, against the sum over the places
changed one by one; and the same with one of them alone.

| model | sample | all at once | pictures | words | filling values of the noisy action | time |
|---|---:|---:|---:|---:|---:|---:|
| Depth Anything 3 small | | 0 % (none) | | | | |
| GraphCast | | 0 % (none) | | | | |
| SmolVLA | 0 | 77.1 % | 42.4 % | 3.3 % | 68.8 % | 41.0 % |
| SmolVLA | 3 | 78.7 % | 53.2 % | 18.1 % | 62.0 % | 43.4 % |
| pi0 | 0 | 82.1 % | 37.5 % | 7.0 % | 76.3 % | 52.5 % |
| pi0 | 3 | 95.6 % | 93.6 % | 46.6 % | 76.2 % | 60.0 % |

**The filling values are no sensor's reading.** The models work with 32 values per action step and the robot has 6; the
other 26 are drawn as noise at the start and carry nothing about the robot or its surroundings. In three of the four
rows they change the outputs more than the pictures do, but the outputs counted there include the velocities of the 26
filling values themselves. So the same was measured for **the joints alone**: only the velocities of the 6 joints
count, and the filling values are kept as they are in "all at once" (`serve_robot run --joints-only`). Their own column is from 16 random
changes of them alone, against the same sum over the joints.

| model, joints alone | sample | all at once | pictures | words | time | filling values |
|---|---:|---:|---:|---:|---:|---:|
| SmolVLA | 0 | 45.6 % | 39.3 % | 2.3 % | 11.8 % | 0.2 % |
| SmolVLA | 3 | 61.5 % | 48.1 % | 16.2 % | 24.1 % | 0.4 % |
| pi0 | 0 | 36.9 % | 28.4 % | 5.2 % | 19.9 % | 0.04 % |
| pi0 | 3 | 74.4 % | 69.4 % | 40.5 % | 39.3 % | 0.06 % |

**The filling values hardly move the joints.** What they change is almost only their own outputs, which nobody uses.
Of the inputs without a place the pictures move the joints most. The shares within a distance and the responses to far
inputs are the same as above to the digits shown (they count the joints only in both cases).
The two samples differ much, so no single number describes a model.

## Limits

- One or two samples per model; for GraphCast one state and 40 vertices. Of Depth Anything 3 and GraphCast a part of the inputs was changed only in random
  directions; the number is in the tables.
- The size of a change is relative to a tensor's own deviation. Pictures, words and joints are different things, and the
  shares in section 3 depend on that choice.
- Differences of 32-bit runs carry rounding errors. They do not matter here: the same input twice gives the same bits,
  and for a change 10,000 to 100,000 times smaller than the one used the sum of squares of the outputs' change is 1e-7 of the
  signal or less (looked at for single places of every model, GraphCast included).
- **ONNX Runtime with several threads must not be used for GraphCast.** Version 1.29.0 loses terms when several threads add
  into the same rows of a `ScatterND` with addition: the same input then gives other outputs every time, by up to 4
  where the values are of the order of 6 (one such node alone, random numbers). `dyne_export.serve` runs such a model with one thread.
  Of GraphCast's 201 runs the first 63 were made so with the exported file, the other 138 with 4 threads and a copy of the file in
  which `ScatterElements` (axis 0, the indices expanded to the shape of the updates) stands in place of the 18 nodes. On the
  measured input the copy gave the exported file's bits; the other runs were not made twice.
- The response to a change of this size is not quite linear in Depth Anything 3: at a tenth of the change the squares
  fall by 26 to 880 times, not by 100 (three patches).

## How

```text
dyne sn-diagnose da3-small/model.onnx --places 16x16 --elements-file elements.txt --devices 4 --data pairs.npy \
    --run-with "python -m dyne_export.serve da3-small/model.onnx" -o da3.json
dyne sn-diagnose graphcast/model.onnx --places-file places.txt --elements-file elements.txt --devices 4 --data inputs/ \
    --directions 32 --probes 40 --run-with "python -m dyne_export.serve graphcast/model.onnx" -o graphcast.json
python -m dyne_export.serve_robot samples --policy smolvla --checkpoint smolvla_base --tokenizer tokenizer.json \
    --dataset svla_so101_pickplace --cameras up,side --out robot
dyne sn-diagnose smolvla_base/model.safetensors --places-file robot/places.txt --elements-file robot/elements.txt \
    --devices 6 --data robot/samples -o smolvla.json \
    --run-with "python -m dyne_export.serve_robot run --policy smolvla --checkpoint smolvla_base --shapes robot/shapes.json"
```

For GraphCast the call was made with `--keep FOLDER` behind `dyne_export.serve graphcast/model.onnx`, so that it could be stopped and
go on, and from the 64th run on with the copy named under Limits in place of `graphcast/model.onnx`; the file given to
`sn-diagnose` itself, whose SHA-256 is in the output, was the exported one.

No weights and no data are in the repository.
