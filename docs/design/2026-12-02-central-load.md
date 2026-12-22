# Central load against the number of devices: what is measured, and what would count as a pass

- Date: 2026-12-02
- Issue: #246
- Status: design for the measurement, written before the runs. The pass statements in "Expected shape" are
  **proposals for the maintainer**; the measurement reports the numbers either way.
- Written by an AI assistant (Claude Code).

## Question

PENA's design says the central computer's standing load should not grow in proportion to the work of the devices:
devices exchange values only with their neighbours, and the PC only configures, monitors, visualises and exports.
How does the central load actually grow with the number of devices, compared with a central computer that does the
computation?

## Two forms, same problem

The problem is the 2D heat equation from `dyne-sim2d` with `crates/heat2d-actor`. Every device has the same block of
16 × 16 grid points, so the whole grid grows with the number of devices N:
- N = 4, 16, 36, 64, 100, 144;
- a square layout of √N × √N devices;
- stable time step dt = 0.2 h².

**(a) PENA's form.** Each device computes its block and exchanges border values with its neighbours directly (UDP,
not through the PC). The PC receives only the monitoring messages that the firmware sends:
- `field2d` summary: at most 200 B, every `field_every` = 50 steps;
- `rt` timing: about 110 B, plus a `status` message of about 80 B, every `rt_every` = 100 steps.

These are the firmware's defaults (`node-esp32/main/node_v2.c`). The sizes are taken from the firmware's message
templates filled with full-length values.

**(b) The central form.** Every device sends its data to one central computer, which computes the whole field. Two
variants:
- **(b1) full state:** each device sends its block every step (16 × 16 × 8 B + 24 B header). The central computer
  holds and steps the whole grid.
- **(b2) raw readings:** each device sends one reading per step (8 B + 24 B header), as a sensor node would. The
  central computer still computes the whole field.

## What counts as central load (per simulated step)

| Quantity | (a) PENA | (b) central |
|---|---|---|
| Messages received by the PC | N × (1/50 + 2/100) | N |
| Bytes received by the PC | N × (200/50 + (110 + 80)/100) | N × 2072 (b1) or N × 32 (b2) |
| PC compute time | none for the field (monitoring only) | one step of the whole grid: measured, wall time of a single-device run of `dyne-sim2d` on the N-device grid |
| Per-device traffic | border values to neighbours: measured from `dyne-sim2d`'s per-device byte counts | 2072 B (b1) or 32 B (b2) |
| Total traffic (all devices) | sum of the above | N × per-device |

Memory of the central computer: (b) holds the whole grid, N × 256 × 8 B; (a) holds a summary per device.

PC compute time is measured on this cloud machine with the same WebAssembly solver the devices run, so it shows the
growth with N, not the speed of a real central computer, which would run native code. Wall times are reported but not
checked in CI. Message and byte counts are deterministic and are checked.

## Expected shape (written before the runs)

- (a) PC messages and bytes per step grow linearly with N, with a small constant: 0.04 messages and about 5.9 B per
  device per step. PC compute for the field: zero at every N.
- (a) Per-device traffic stays constant with N: a device has at most 4 neighbours. Total traffic grows linearly.
- (b) PC messages and bytes grow linearly with N, with a large constant: 1 message per device per step. PC compute
  grows linearly with N (whole-grid area), and so does its memory.
- **Where PENA's form is worse** (expected, to be reported, not hidden):
  - total network traffic against (b2): a device sends 4 borders × 16 values × 8 B ≈ 600 B per step against 32 B
    of raw readings;
  - the PC's monitoring traffic still grows with N, so some central load remains.

**Proposed pass statements** (for the maintainer to confirm or change; the measurement does not depend on them):
1. **PC load ratio:** at N = 144, the PC's received bytes per step in (a) are below 1 % of those in (b1), and its
   messages below 5 % of those in (b).
2. **No central computation:** the PC's compute for the field in (a) is zero at every N, while in (b) it grows at
   least in proportion to N.
3. **Constant device traffic:** the largest per-device traffic in (a) is the same for every N ≥ 16, bit for bit in
   the byte counts.

## Check in CI

For N = 4 and 16: the per-device and central message and byte counts of (a) and (b) equal pinned values. They come
from `dyne-sim2d`'s counters and the formulas above, so they are deterministic. Wall times are not checked.

## Not in scope

- Real radio contention, or MQTT broker cost per message. Here the broker is counted as part of "central".
- Larger problems per device, or other solvers.
- A PC that joins temporarily to forecast (#55). That is a separate, temporary load.

## Later: the three set-ups with a central device (2026-12-23, #473)

`crates/dyne-split/examples/split_central_edge.rs` (CI step 62) and
`crates/dyne-native/examples/split_three_setups.rs` (CI step 72) weigh the central device in the split decision.
For a heat room they compare three set-ups: all central (the boards send their readings and the central device
steps the room), all on site (no central device), and split (the boards step the room and send one summary per
region every k steps, as in `split_summary`, CI step 71). Next to a home PC in the household, the boards' energy is
lowest for all central. Next to a cloud machine, all central is refused because the readings would leave the
household, and the split with summaries every 8 steps is chosen. Every energy figure is a placeholder until #247.
The choice is made among these three candidates, not by a search over every placement. That limit stands for
2027-02-21.
