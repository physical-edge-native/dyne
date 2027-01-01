# Depth Anything 3 small with its weights kept, on 100 photographs

Status: 2026-12-29. Measured. The plan below was written and pushed before any picture was fetched (commit `05074d1`) and is
unchanged.
Written by an AI assistant (Claude Code) for issue #561.

The table in `docs/2026-12-28-conversion-of-public-models.md` rests on 8 crops of 2 photographs. This measures the same
conversion on more pictures. Nothing is trained. The older table stays, whichever of the two is better.

## The plan

- **Pictures.** 200 of Open Images V4, validation set, licence CC BY 2.0, in rising order of ImageID, listed with their authors in
  `docs/2026-12-29-photographs-used.md`. The first 100 are for the baselines only, the next 100 for the measures. None is left
  out by its content or result; one that cannot be read is named here and replaced by the next in the list.
- **Input.** A picture is turned by the list's `Rotation` if that is given and not 0 (2 of the 200; read as degrees against the
  clock). The shorter side is scaled to 224 pixels (bicubic), the middle 224 x 224 are cut out, and the model's own
  normalisation is applied. One crop per picture.
- **The original.** The outputs of the exported model in ONNX Runtime 1.29.0 with one thread.
- **Runs.** `halo` 0, 1, 2 and 4 with `pool` 2, 4 and 8: all twelve are reported. `pool` 1 with `halo` 1 on the first 10 of the 100
  pictures is the check of the method (at most 1e-4 (1 + |expected|) from the original). Four parts, `--neighbors radius:1.5`,
  weights unchanged.
- **Measures.** 1 minus the relative L2 distance over all 100 pictures together, for each of the four outputs, and for all together with
  every output divided by its standard deviation over the 100. For depth and confidence also per picture: the median, the
  10th percentile and the worst, and in how many of the 100 pictures a run does worse than the best baseline (the one with the
  highest measure over all pictures for that output).
- **Baselines** from the first 100 pictures: a constant (of the camera's numbers, each one's mean), the mean picture, and the
  output for the picture before. Beside them, and marked as knowing the answer: each picture's own mean.
- No run is passed or failed, except the check with `pool` 1.

## Results

**The conversion does clearly worse on these pictures than the older table says.** In depth every run is below its value there, by
0.02 to 0.17. All 200 pictures could be read; none was replaced. The check passed: with `pool` 1 and `halo` 1 the largest
difference on the first 10 pictures is 4.3e-6 of the allowed 1e-4 from the original run by Dyne.

Over all 100 pictures together, 1 minus the relative L2 distance:

| halo | pool | MB per picture | all | depth | confidence | extrinsics | intrinsics | depth in the older table (8 crops) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline: a constant | | | 0.583 | 0.614 | 0.542 | 0.999 | 0.878 | |
| baseline: the mean picture | | | 0.621 | 0.656 | 0.577 | 0.999 | 0.878 | |
| baseline: the output for the picture before | | | 0.463 | 0.502 | 0.411 | 0.999 | 0.823 | |
| knows the answer: the picture's own mean | | | 0.667 | 0.647 | 0.697 | — | — | |
| 0 | 2 | 7.67 | 0.851 | 0.913 | 0.793 | 0.999 | 0.951 | 0.965 |
| 0 | 4 | 3.02 | 0.751 | 0.845 | 0.660 | 0.998 | 0.918 | 0.940 |
| 0 | 8 | 1.86 | 0.667 | 0.764 | 0.566 | 0.998 | 0.894 | 0.933 |
| 1 | 2 | 9.42 | 0.883 | 0.935 | 0.835 | 0.999 | 0.956 | 0.966 |
| 1 | 4 | 4.55 | 0.797 | 0.880 | 0.719 | 0.998 | 0.920 | 0.952 |
| 1 | 8 | 3.28 | 0.711 | 0.809 | 0.614 | 0.998 | 0.895 | 0.940 |
| 2 | 2 | 9.33 | 0.896 | 0.939 | 0.855 | 0.999 | 0.956 | 0.969 |
| 2 | 4 | 5.95 | 0.836 | 0.902 | 0.775 | 0.999 | 0.926 | 0.954 |
| 2 | 8 | 4.68 | 0.764 | 0.838 | 0.688 | 0.998 | 0.904 | 0.949 |
| 4 | 2 | 11.35 | 0.927 | 0.956 | 0.899 | 0.999 | 0.958 | 0.975 |
| 4 | 4 | 8.37 | 0.885 | 0.931 | 0.841 | 0.998 | 0.932 | 0.960 |
| 4 | 8 | 7.92 | 0.854 | 0.909 | 0.801 | 0.998 | 0.922 | 0.960 |

Picture by picture; "lost" counts the pictures on which the run does worse than the best baseline, the mean picture:

| halo, pool | depth: median | 10th percentile | worst | lost of 100 | confidence: median | 10th percentile | worst | lost of 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline: a constant | 0.779 | 0.557 | 0.272 | 66 | 0.589 | 0.360 | 0.253 | 65 |
| baseline: the mean picture | 0.788 | 0.624 | 0.329 | 0 | 0.629 | 0.317 | 0.190 | 0 |
| baseline: the output for the picture before | 0.692 | 0.291 | -0.498 | 74 | 0.538 | 0.107 | -1.704 | 71 |
| knows the answer: the picture's own mean | 0.797 | 0.571 | 0.341 | 57 | 0.770 | 0.587 | 0.490 | 37 |
| 0, 2 | 0.948 | 0.882 | 0.703 | 0 | 0.879 | 0.733 | 0.324 | 13 |
| 0, 4 | 0.909 | 0.801 | 0.636 | 2 | 0.770 | 0.516 | 0.262 | 32 |
| 0, 8 | 0.880 | 0.710 | 0.541 | 17 | 0.678 | 0.447 | 0.255 | 48 |
| 1, 2 | 0.957 | 0.911 | 0.775 | 0 | 0.903 | 0.764 | 0.541 | 8 |
| 1, 4 | 0.927 | 0.845 | 0.669 | 0 | 0.825 | 0.596 | 0.463 | 19 |
| 1, 8 | 0.893 | 0.770 | 0.585 | 7 | 0.714 | 0.512 | 0.344 | 42 |
| 2, 2 | 0.960 | 0.919 | 0.831 | 0 | 0.921 | 0.798 | 0.584 | 5 |
| 2, 4 | 0.941 | 0.870 | 0.783 | 0 | 0.855 | 0.685 | 0.502 | 11 |
| 2, 8 | 0.913 | 0.806 | 0.640 | 2 | 0.764 | 0.592 | 0.426 | 29 |
| 4, 2 | 0.974 | 0.939 | 0.870 | 0 | 0.946 | 0.863 | 0.677 | 2 |
| 4, 4 | 0.954 | 0.898 | 0.856 | 0 | 0.905 | 0.784 | 0.537 | 7 |
| 4, 8 | 0.941 | 0.875 | 0.818 | 0 | 0.868 | 0.738 | 0.460 | 11 |

- **In depth** every run is above every baseline over all pictures. Picture by picture `pool` 8 loses to the mean picture on 17 pictures
  at halo 0, 7 at halo 1 and 2 at halo 2; `pool` 4 on 2 at halo 0; the other runs on none.
- **The confidence is much weaker. With halo 0 and `pool` 8 it is below the baseline** (0.566 against 0.577) and not usable. Every
  run loses to the mean picture on some pictures, from 2 to 48 of 100.
- **The halo matters more than the older table let expect.** At `pool` 8 the depth goes from 0.764 to 0.909 from halo 0 to halo 4. For the
  bytes it costs, a wider halo and finer means help about equally here: from halo 0, `pool` 4 the depth gains 0.086 for 5.3 MB
  more by halo 4, and 0.068 for 4.6 MB more by `pool` 2.
- The extrinsics say nothing: a constant reaches 0.999. The intrinsics are above the baselines in every run.
- Whether any of this is good enough for a use is not judged here.

**Why the older table was better** was not examined. It has 8 crops of 2 pictures, taken at random from the pictures at another
scale; the pictures here are whole scenes cut to the middle, and there are 100 different ones. The new figures are the ones to quote.

## Limits

- The measure is the distance from the original's outputs, not from true depths: how well the original itself does is not in it.
- One crop per picture of 224 x 224 pixels, one model size, one division into four quarters.
- All workers ran on one computer; the bytes are counted, no network was used and no time was measured.

## How

```text
python -m dyne_export.photographs list --csv validation-images-with-rotation.csv --count 200 --out list.json --table pictures.md
python -m dyne_export.photographs inputs --list list.json --model da3-small/model.onnx --pictures pictures --out in
dyne partition da3-small/model.onnx --ai-mode structure-native --convert-mode inherit --places 16x16 --neighbors radius:1.5 \
    --elements-file elements.txt --devices 4 --halo H --pool P --data two-samples.npy -o out/
dyne run out/ --inputs in/measure --outputs result-H-P
python -m dyne_export.photographs measure --list list.json --inputs in --outputs NAME=result-H-P ...
```

(`--data` is required for `pool` above 1 and only gives the measure in the plan; two older samples were used for it.)
