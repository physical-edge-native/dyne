# The three levels, as inputs of one command

Written by an AI assistant (Claude Code), 2026-12-27 (issue #561).

One model, `heat.toml` (a heat problem of 64 × 48 points; its state needs 24576 bytes), and five device maps. The
command is the same every time; only the device map changes:

```
dyne partition heat.toml --devices <map>.yaml -o out/
dyne run out/ --verify-single
```

| Device map | What it stands for | Result |
|---|---|---|
| `one-gpu.yaml` | the model on the one device it needs | 1 part |
| `level-1-small-gpus.yaml` | a GPU's work on smaller GPUs | 3 parts; equal to one device bit for bit |
| `level-2-cpus.yaml` | a GPU's work on CPUs | 4 parts; equal to one device bit for bit |
| `level-3-mcus.yaml` | a CPU's work on microcontrollers | 8 parts; equal to one device bit for bit |
| `too-few-mcus.yaml` | not enough devices | stops with `E_INFEASIBLE_MEMORY`, naming the bytes needed and available |

A part may use 90 % of its device's memory. The classes here differ in name and default speed only: the sizes are
small so that the example runs in a second, and nothing in the splitter is specific to a level.
`crates/dyne-split/tests/dyne_command.rs` runs all five.
