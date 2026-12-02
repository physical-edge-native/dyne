# Central load against the number of devices: results (simulator)

Written by an AI assistant (Claude Code) on 2026-12-02 for GitHub issue #246. The design was written before the runs:
`docs/design/2026-12-02-central-load.md`. Reproduce with `python scripts/central_load.py --fig ... --dat ...`.
`scripts/ci-check.sh` step 29 checks the counts for N = 4 and 16.

## Setup

- **Problem:** 2D heat in `dyne-sim2d` with the WebAssembly heat solver. Every device has a block of 16 × 16 points
  in a √N × √N layout, with N = 4, 16, 36, 64, 100, 144. dt = 0.2 h², 100 steps. Every run is bit-exact with the
  single-solver run.
- **(a) PENA's form:** the devices exchange border values with their neighbours. The PC receives only the firmware's
  monitoring messages. Their sizes come from the firmware's templates filled with full-length values: `field2d`
  144 B every 50 steps, `rt` 103 B and `status` 63 B every 100 steps.
- **(b) The central form:** each device sends its block every step (b1, 2072 B) or one reading (b2, 32 B), and one
  computer steps the whole grid.
- **Central compute:** the wall time per step of a one-device `dyne-sim2d` run on the whole grid, on this cloud
  machine, with the same WebAssembly solver. It shows the growth with N, not a real central computer's speed. It
  includes the simulator's own reference solve of the same grid.

## Results (per simulated step)

| N | (a) per device, largest | (a) PC: messages | (a) PC: bytes | (b) PC: messages | (b1) PC: bytes | (b2) PC: bytes | (b) PC compute | (a) all devices: bytes |
|---|---|---|---|---|---|---|---|---|
| 4 | 328 B | 0.16 | 18 B | 4 | 8 288 B | 128 B | 0.16 ms | 1 330 B |
| 16 | 656 B | 0.64 | 73 B | 16 | 33 152 B | 512 B | 0.36 ms | 7 945 B |
| 36 | 656 B | 1.44 | 163 B | 36 | 74 592 B | 1 152 B | 0.71 ms | 19 843 B |
| 64 | 656 B | 2.56 | 291 B | 64 | 132 608 B | 2 048 B | 1.44 ms | 37 027 B |
| 100 | 656 B | 4.00 | 454 B | 100 | 207 200 B | 3 200 B | 2.41 ms | 59 494 B |
| 144 | 656 B | 5.76 | 654 B | 144 | 298 368 B | 4 608 B | 2.93 ms | 87 246 B |

![Central load against the number of devices](../figs/2026-12-02-central-load.png)

Data: `figs/2026-12-02-central-load.dat`. The wall times come from one run each and were not repeated, so treat them as approximate.

## Against the expected shape and the proposed pass statements

| Statement (proposal, from the design) | Result |
|---|---|
| 1. At N = 144, the PC's bytes in (a) are below 1 % of (b1), and its messages below 5 % of (b) | **met:** 0.22 % of the bytes; 4.0 % of the messages |
| 2. No central field computation in (a); in (b) it grows at least in proportion to N | **(a) met.** **(b) partly met:** from N = 36 to 144 the time grows 4.1× for 4× the devices, but from N = 4 to 36 only 4.4× for 9×, because a fixed cost per step dominates small grids |
| 3. The largest per-device traffic in (a) is the same for every N ≥ 16 | **met:** 656 B per step (4 borders × 164 B), bit for bit |

The design expected about 5.9 B of monitoring per device per step. The firmware's actual message sizes give 4.5 B,
because the design used upper bounds.

## Where PENA's form is worse

- **Total network traffic.** All devices together send 87 kB per step at N = 144, 19 times the 4.6 kB of (b2), where
  each device sends one reading. Neighbour exchange moves border values that a central computer reading only sensors
  would not need. (b1), where each device sends its whole state, moves 3.4 times more than (a).
- **The PC's monitoring load still grows with N.** It grows linearly, about 4.5 B and 0.04 messages per device per
  step. At N = 144 that is 654 B and 5.8 messages per step: small, but not constant. Longer report intervals
  (`field_every`, `rt_every`) lower it in proportion.
- **The devices compute.** Each device's processor runs the solver; in (b) the devices only send.

## Limits

- No radio contention, no broker cost per message (the broker counts as central), simulated network.
- One problem size per device and one solver.
- Central compute is measured with the interpreted WebAssembly solver on this machine. A native central program
  would be faster by a constant factor; the growth with N is what the figure shows.
