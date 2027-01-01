# Constant-velocity prediction on a board within 0.1 s

*Design note, 2027-01-01, issues #656 and #666. Written by an AI assistant (Claude Code). Instructions are counted; every
time is an estimate from them. No board has run this.*

## The question

Six boards predict what moves in a room, ten times per second, each for its own area, exchanging with neighbours only
(the demonstration in [oersted](https://github.com/physical-edge-native/oersted), its experiment 4). The work is in one
place: for every patch of 3 by 3 cells, compare the picture of its surroundings with the one of 0.5 s ago under 13 by 13
shifts. In full, this takes about 1.4 s per step. The interpreter on a board needs about 310 ns per WebAssembly instruction
(wave run of 2026-11-17; the room-shape runs of 2026-11 gave 300 to 450 ns).

## Decision

`crates/motion-actor` does a short search with a limit on the work of a step:

- only patches with something in them (occupancy above 0.3), the last shift first, then from the nearest outwards, and a
  shift is given up as soon as it is worse than the best. Without the limit this gives the shifts of the full search
  (compared with the definition in `tests/areas.rs`);
- **at most about 700 rows of cells compared per step**. Patches left over keep their last shift and come first in the next
  step. The limit counts rows, not time, so that a recorded step can be computed again bit for bit;
- a shift older than 3 steps is not used: the patch stays where it is, and the board counts it;
- whole numbers only, one byte per cell. No mathematical functions, no heap;
- cells and shifts are exchanged separately, six bytes in each number of a message, so the wire format stays as it is. Boards that exchange in step give the bits of one board with the whole room, as
  long as the limit is not reached. By the clock, a board uses the newest values it has and moves them on by their age;
- nothing comes from the area of a neighbour that has been silent for too long, and the board reports that.

**Cost of a step at the limit**, counted with the messages of five neighbours and a picture that has something in every patch:
210,000 instructions with 700 rows, **65 ms at 310 ns, 95 ms at 450 ns**; 137,000 with 300 rows, 42 to 62 ms. Each row is
about 180 instructions. The radio and the sensor come on top. So 700 rows fit 0.1 s only if the boards are near 310 ns; if
not, the limit has to be 300 to 500. The measurement of 2027-01-12 decides it. Most steps are far below the limit: in the
simulated film room the median is 30 rows. Memory: 64 KiB, and 36 KiB of code.

## What the limit costs

Simulated film room of oersted (24 episodes, 200 moments each, six areas, 15 steps per second). A cell counts as occupied
above one half. "Wrong" is the share of cells that differ from what came 0.5 and 1.5 s later.

| Limit (rows) | Messages | Wrong | Board steps in which a patch waited longer than 3 steps, of 27,648 |
|---:|---|---:|---:|
| none | in step | 0.652 % | 0 |
| none | one step late | 0.654 % | 0 |
| 1000 | one step late | 0.656 % | 20 |
| **700** | one step late | **0.654 %** | 116 |
| 500 | one step late | 0.659 % | 296 |
| 300 | one step late | 0.676 % | 694 |
| nothing moves at all | | 0.712 % | |

Differences in the third decimal are noise. That shifts up to 0.33 s old cost no visible contacts with the robot was tested in
oersted (experiment 4, G8), not here.

## The other ways

| Way | Estimate for the slowest board's step | Same bits as the PC | Why not, or not now |
|---|---|---|---|
| Full search in the module | 1.4 to 1.6 s | yes | 15 times too slow |
| **Short search with a limit of 700 rows** | **65 ms (to 95)** | yes | chosen |
| Whole numbers instead of `f32` or `f64` | no further gain | yes | the figures above are for whole numbers already |
| WAMR's fast interpreter | 2.2 to 2.9 times faster on a PC | yes, on the PC | did not load on an ESP32 in 2026-11, cause unknown; can be tried again |
| Modules compiled ahead of time | not known | yes, on a PC | crashes at the first call on this chip (five attempts, 2026-08-07). Other chips (RISC-V) are not those of the demonstration |
| The search as an operation of the firmware in C, called by the module | not known, no native time was ever measured | only if the C code is tested for it | modules have no imports today; this would change the contract between modules and firmware, so it is not done here |
| Two boards per area | less than half only if what moves is spread over both | yes | what moves is often in few patches, which one board then has; twice the boards, more messages |

## Not known

The time on a real board. `scripts/hwday_parts.py` measures it on 2027-01-12 with three boards: the case `motion` (50 steps, at
most 700 rows) and `motionfull` (10 steps, every shift in full). The solver makes its own moving picture for this, no
sensors are needed, and the checksums show whether the boards have the bits of the PC. The firmware has no mode yet that steps by the clock
(#656); until then this runs in step only.
