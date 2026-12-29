# Depth Anything 3 small with its weights kept, on 100 photographs

Status: 2026-12-29, **the plan, written before any picture was fetched or any result known**.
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

None yet.
