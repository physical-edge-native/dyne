# Parts computed in turns, measured

Measured 2027-01-01 against the conditions P1 to P6 of the design record
[2027-01-01-parts-in-turns.md](../design/2027-01-01-parts-in-turns.md), which were written before the code (issues #570, #571
and #572). Written by an AI assistant (Claude Code). "Measured" below is a time taken on the computer named here;
"estimated" is what `dyne partition` printed before the run.

## Result

| | Condition | Result |
|---|---|---|
| P1 | The bits of the run on one device | met in the tests (`tests/turns.rs`, `schedule.rs`, `grid_turns.rs`) |
| P2 | One device of `M` bytes, a model of at least 4 times `M`: peak memory at most `M` plus the program's own | met by the 12 cases that run; one convolution model does not run with a quarter of its weights |
| P3 | Aim: waiting for loading and storing not longer than computing | met in all 25 measured cases |
| P4 | The estimate between 1/1.5 and 1.5 times the measured time | **not met**: 10 of 12 cases on one device, 9 of 13 on three |
| P5 | What worked before keeps its bytes | met in the crate's tests |
| P6 | Killed at 20 random moments and resumed: the same bits | met in the tests (`tests/resume.rs`) for inference and physics; training is killed 8 times there, not 20 |

## The computer

A virtual machine with 4 virtual CPUs (Intel Xeon, 2.3 GHz) and 15 GB of memory, Linux. Files were dropped from the system's
cache before every run; the computer under the virtual machine may still hold them, so the storage speeds of 2 to 3 GB/s are
not those of a disk. Five runs each. Random weights. `python3 scripts/parts_in_turns.py [--devices 3]` makes the tables.
"(fitted)" marks the cases that the constants of the estimate were fitted to; the others were not used for it.

## One device

| model or problem | speeds measured before the row | weights or state, memory of a device | devices x turns | estimated | measured, median (range) | estimated / measured | waiting for parts / computing | peak memory of the process |
|---|---|---|---|---|---|---|---|---|
| transformer, 12 layers of 768, 128 tokens (fitted) | 30 G/s, 2.3 GB/s | 340 MB, 85 MB | 1 x 12 | 1.48 s | 1.50 s (1.40 to 2.00) | 0.99 | 0.03 s / 1.40 s | 76 MB |
| transformer, 6 layers of 1024, 64 tokens | 32 G/s, 2.9 GB/s | 302 MB, 76 MB | 1 x 18 | 0.56 s | 0.59 s (0.58 to 0.72) | 0.94 | 0.02 s / 0.57 s | 50 MB |
| dense, 24 layers of 2048, 1 input (fitted) | 32 G/s, 2.4 GB/s | 403 MB, 101 MB | 1 x 12 | 0.34 s | 0.36 s (0.31 to 0.40) | 0.95 | 0.11 s / 0.25 s | 77 MB |
| dense, 24 layers of 2048, 32 inputs | 32 G/s, 2.3 GB/s | 403 MB, 101 MB | 1 x 12 | 0.62 s | 0.54 s (0.50 to 0.66) | 1.16 | 0.03 s / 0.51 s | 90 MB |
| convolutions, 40 layers of 256, 16 x 16 (fitted) | 32 G/s, 2.4 GB/s | 94 MB, 24 MB | 1 x 14 | 0.77 s | 0.68 s (0.66 to 0.69) | 1.13 | 0.01 s / 0.67 s | 28 MB |
| convolutions, 24 layers of 192, 48 x 48 | | 32 MB, 8 MB | does not run | | | | | |
| heat, 4096 x 4096, 32 steps (fitted) | 32 G/s, 2.6 GB/s | 134 MB, 34 MB | 1 x 20, 16 steps per load | 1.95 s | 2.30 s (2.10 to 2.50) | 0.85 | 0.13 s / 1.40 s | 36 MB |
| heat, 192 x 192 x 400, 32 steps (fitted) | 32 G/s, 2.5 GB/s | 118 MB, 29 MB | 1 x 25, 4 steps per load | 3.41 s | 3.80 s (3.70 to 3.90) | 0.90 | 0.40 s / 2.60 s | 33 MB |
| wave, 2048 x 4096, 32 steps (fitted) | 31 G/s, 2.4 GB/s | 134 MB, 34 MB | 1 x 23, 16 steps per load | 1.22 s | 1.40 s (1.30 to 1.50) | 0.87 | 0.12 s / 0.79 s | 31 MB |
| wave, 160 x 192 x 256, 24 steps | 10 G/s, 2.6 GB/s | 126 MB, 31 MB | 1 x 27, 2 steps per load | 5.04 s | 3.20 s (3.10 to 3.30) | 1.57 | 0.61 s / 2.00 s | 35 MB |
| heat, 1500 x 9000, 40 steps | 31 G/s, 2.4 GB/s | 108 MB, 27 MB | 1 x 20, 32 steps per load | 1.84 s | 1.70 s (1.60 to 1.90) | 1.08 | 0.10 s / 0.98 s | 30 MB |
| airflow (lattice Boltzmann), 64 x 64 x 128, 8 steps (fitted) | 32 G/s, 2.7 GB/s | 80 MB, 20 MB | 1 x 32, 1 steps per load | 2.20 s | 2.40 s (2.40 to 2.50) | 0.92 | 0.27 s / 1.70 s | 22 MB |
| airflow, 96 x 80 x 72, 12 steps | 32 G/s, 2.6 GB/s | 84 MB, 21 MB | 1 x 71, 1 steps per load | 3.26 s | 5.50 s (5.20 to 5.90) | 0.59 | 0.55 s / 4.40 s | 22 MB |

- The program itself needs about 7 MB, which is in the peak memory and not in a device's memory.
- The convolution model that does not run has an operator that needs 7.7 MB for its input, its result and the pieces of its
  weights; 90 % of the device's 8 MB is 7.2 MB. Computed values are not cut into pieces on one device, only weights are.
- The two estimates outside the condition: for the wave problem, `dyne measure` had found 10 G operations/s where the other
  rows have 30 to 32; for the second airflow problem the slabs are one layer thick, and the time per point was higher than in
  the case the constant was fitted to. Why it was higher was not looked into.
- Another heat problem (400 steps, in the section on saving) took 1.5 to 1.7 times its estimate.

## Three devices on one computer

The devices are threads of one process, and the speeds were measured with three processes at a time. The times have no network in
them, and the estimates are given without it. These rows say nothing about three separate computers.

| model or problem | speeds measured before the row | weights or state, memory of a device | devices x turns | estimated | measured, median (range) | estimated / measured | waiting for parts / computing | peak memory of the process |
|---|---|---|---|---|---|---|---|---|
| transformer, 12 layers of 768, 128 tokens (fitted) | 30 G/s, 1.0 GB/s | 340 MB, 85 MB | 3 x 12 | 0.56 s | 0.95 s (0.89 to 1.00) | 0.58 | 0.05 s / 0.84 s | 203 MB |
| transformer, 6 layers of 1024, 64 tokens | 31 G/s, 1.1 GB/s | 302 MB, 76 MB | 3 x 18 | 0.29 s | 0.43 s (0.42 to 0.45) | 0.68 | 0.09 s / 0.36 s | 129 MB |
| dense, 24 layers of 2048, 1 input (fitted) | 30 G/s, 1.2 GB/s | 403 MB, 101 MB | 3 x 4 | 0.14 s | 0.27 s (0.26 to 0.27) | 0.54 | 0.07 s / 0.15 s | 224 MB |
| dense, 24 layers of 2048, 32 inputs | 20 G/s, 1.1 GB/s | 403 MB, 101 MB | 3 x 4 | 0.36 s | 0.42 s (0.40 to 0.44) | 0.86 | 0.05 s / 0.32 s | 239 MB |
| convolutions, 40 layers of 256, 16 x 16 (fitted) | 17 G/s, 1.1 GB/s | 94 MB, 24 MB | 3 x 4 | 0.49 s | 0.50 s (0.46 to 0.58) | 0.98 | 0.02 s / 0.45 s | 71 MB |
| convolutions, 24 layers of 192, 48 x 48 | 31 G/s, 1.1 GB/s | 32 MB, 8 MB | 3 x 24 | 0.84 s | 1.30 s (1.20 to 1.30) | 0.65 | 0.01 s / 1.10 s | 107 MB |
| heat, 4096 x 4096, 32 steps (fitted) | 20 G/s, 1.0 GB/s | 134 MB, 34 MB | 3 x 7, 16 steps per load | 1.93 s | 1.60 s (1.40 to 1.70) | 1.21 | 0.06 s / 0.77 s | 84 MB |
| heat, 192 x 192 x 400, 32 steps (fitted) | 17 G/s, 1.1 GB/s | 118 MB, 29 MB | 3 x 9, 4 steps per load | 3.09 s | 2.10 s (2.00 to 2.40) | 1.47 | 0.19 s / 1.10 s | 76 MB |
| wave, 2048 x 4096, 32 steps (fitted) | 18 G/s, 1.2 GB/s | 134 MB, 34 MB | 3 x 8, 16 steps per load | 1.21 s | 0.92 s (0.90 to 0.98) | 1.31 | 0.07 s / 0.38 s | 72 MB |
| wave, 160 x 192 x 256, 24 steps | 17 G/s, 1.1 GB/s | 126 MB, 31 MB | 3 x 14, 4 steps per load | 1.78 s | 1.70 s (1.60 to 1.80) | 1.05 | 0.26 s / 1.00 s | 79 MB |
| heat, 1500 x 9000, 40 steps | 17 G/s, 1.1 GB/s | 108 MB, 27 MB | 3 x 7, 32 steps per load | 1.89 s | 1.20 s (1.10 to 1.30) | 1.58 | 0.05 s / 0.49 s | 67 MB |
| airflow (lattice Boltzmann), 64 x 64 x 128, 8 steps (fitted) | 31 G/s, 1.1 GB/s | 80 MB, 20 MB | 3 x 11, 1 steps per load | 1.18 s | 1.30 s (1.30 to 1.40) | 0.91 | 0.13 s / 0.72 s | 52 MB |
| airflow, 96 x 80 x 72, 12 steps | 17 G/s, 1.2 GB/s | 84 MB, 21 MB | 3 x 23, 1 steps per load | 2.63 s | 2.80 s (2.70 to 3.00) | 0.94 | 0.32 s / 1.90 s | 51 MB |

- Every model and problem ran faster with three devices than with one, by 1.3 to 2.0 times, not by 3. Three independent runs
  on one device, started together, took about 1.6 times as long as one alone: the computer, not the division, sets part of
  this limit.
- The speed found by `dyne measure` was between 17 and 31 G operations/s from one row to the next. That alone moves an
  estimate by a factor of nearly 2.
- The peak memory was below the sum of the three devices' memory in every case but the small convolution model: 107 MB, and
  the devices have 24 MB together. `dyne verify` on the same directory, which computes nothing, takes 92 MB: these are the
  lists of who computes and sends which elements. Three devices that share the columns of an image have one short stretch
  per row and channel in them. They are the program's own memory and are not counted in the estimate of a device's memory; on a
  small device they would matter. P2 was written for one device, which has no such lists.

## Saving

One run each way, three times; the ranges overlap, so the cost of saving is smaller than the difference between two equal
runs. By the program's own clock: an inference in 12 turns for 8 inputs, 12 saves, 0.13 to 0.14 s of 11.3 to 12.6 s; heat, 400 steps,
7 to 8 saves of 67 MB, 0.53 to 0.59 s of 13 to 14 s. The default aims at a twentieth of the time.

## What the first measurement showed

The first tables were worse, and the causes were repaired with the same bits:

- A dense layer whose weights are stored transposed, shared by several devices, gathered its weights number by number: the dense model
  with 1 input took 0.59 s on three devices, 0.21 to 0.27 s after the repair.
- Convolutions were computed for 8 to 18 output positions at a time, too few for the processor's vector instructions: 2.5 s,
  now 0.8 to 1.3 s on three devices. Ordinary runs of convolutions use the same code: 1.07 s instead of 1.27 s in one comparison.
- The system's allocator kept freed memory for every thread: 528 MB for three devices with 303 MB together, now 212 to 224 MB.
  The price for physics was 5 to 15 % more time.
- A run collected all final values of a grid before it found that they were too many to be given back: 41 MB for an airflow problem on a
  device of 20 MB, now 22 MB.
- The estimate of a physics problem left out writing the first state and reading the last one.

## Limits

- Inference only for ONNX models; the values between turns stay in memory.
- A schedule names its model by a hash of the model file without the weights in external files: weights changed after the
  split are not noticed by a run. A saved state does check them.
- No real network, no GPU and no microcontroller was measured.
