# A2 heat model handed to Dyne

Files for Dyne's check that a split run of stokes's A2 model gives the same result as the single run (Dyne issue 528).
Written by `scripts/handoff_dyne.py` (stokes issue #73) from the full A2 heat run of the first comparison
(design record: [docs/design/2026-12-11-first-comparison.md](../../docs/design/2026-12-11-first-comparison.md)).

- **Model**: A2, one small dense network shared by every grid point, on the heat field at 128 x 128. Widths
  [10, 39, 39, 1] (2029 parameters), tanh hidden layers, linear output, 64-bit floats. This is **seed 0 of the chosen
  trial** (learning rate 0.001, batch 1024 points; chosen by the rule fixed before the run, issue #57).
- **Files**: `a2-heat.dynm` (Dyne's model file, version 1), `a2-heat.dynm.json` (input and output scales, applied
  outside the network), `input.f64` and `source.f64` (the field and the source density at step 500 of test trajectory 0),
  `output.f64` (stokes's NumPy result of one A2 step from them). Arrays are raw little-endian float64, row-major,
  128 x 128.
- **`manifest.json`**: the stokes commit and tree the files were written at (with a clean working tree), the boundary
  faces, a plain description of the model's form (including the halo at the grid edge), and the SHA-256 of every file.
- **Check**: `stokes.handoff.read_and_step` rebuilds the model from these files alone and reproduces `output.f64` bit
  for bit (`tests/test_handoff.py`).

These files are an interface for Dyne's check, not a result of the comparison. The comparison's results are reported
separately.

Written by an AI assistant (Claude Code).
