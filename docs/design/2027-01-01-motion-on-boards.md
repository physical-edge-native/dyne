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
- **a board predicts its own patches only, wherever they land**, also beyond its area. Neighbours exchange cells, for the comparison
  near the border, once per step. Everything is moved by exactly one board. In step, the boards' predictions put together are the bits of
  one board with the whole room, as long as the limit is not reached. By the clock, a board compares with the newest cells it
  has. The first form was another: a board collected what lands in its own area, and neighbours exchanged shifts too. oersted
  found that a thing could vanish for a step at a border, when one board used the new shift and the other still the old one.
  In its simulation this cost contacts with the robot: +3.6 points (1.6 to 6.0) against the full computation in the open room at 700
  rows, more than the 3 it allowed, while one board for the whole room had none of it. The new form meets the condition at 700 rows, see below;
- six cells travel in each number of a message, so the wire format stays as it is;
- a board that is off predicts nothing, and its neighbours go on. Whoever puts the maps together must treat its area as unknown.

**Cost of a step at the limit**, counted with the messages of five neighbours and a picture that has something in every patch:
148,000 instructions with 700 rows, **46 ms at 310 ns, 67 ms at 450 ns**; 67,000 with 300 rows, 21 to 30 ms. Each row is
about 200 instructions. The radio and the sensor come on top. The measurement of 2027-01-12 decides whether 700 rows fit. Most steps are far below the limit: in the
simulated film room the median is 30 rows. Memory: 64 KiB, and about 30 KiB of code.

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

These runs used the first form, with shifts one step late. Differences in the third decimal are noise. At 0.1 s per step
oersted counted a shift that was too old in 0.3 % of the board steps at 700 rows and in 2.8 % at 300 (12 episodes).
That shifts up to 0.33 s old cost no visible contacts with the robot was tested in
oersted (experiment 4, G8), not here.

### Contacts with the robot

oersted counted contacts in its simulation, 1000 episodes and 265 pushes per room, new seeds, commit 2f407bb1, neighbours' cells
always one step old. Extra contacts against the full computation, in points; the condition, written before, allows at most 3
at the upper end:

| Limit (rows) | Open room | Furniture room | Condition |
|---:|---|---|---|
| 700 | +1.5 (0.4 to 3.019) | +1.1 (-0.4 to 3.019) | missed by a hair in both |
| 300 | upper end 2.6 | upper end 4.2 | missed in the furniture room |

After that, a last and larger test with the same condition, 700 rows, 1011 pushes per room: +0.79 (-0.10 to 1.68) in the open room and
+1.29 (0.50 to 2.18) in the furniture room. **The condition is met at 700 rows**, also if no neighbour's cells ever come in time, so the
wait for them may be short. The boards' prediction is still a little worse than the full computation: in the furniture room the whole
range lies above 0. 300 rows did not meet the condition, so a board that is too slow for 700 rows needs another solution.

## Steps by the clock

In the synchronous mode every board waits for every neighbour, so one lost board stops all. For a room that is watched, the
firmware has a second mode, `"clock":{"period_ms":100,"wait_ms":10,"t0_us":T,"log":true}` in the start message:

- step k begins at T + k * 100 ms of the synchronised time, on every board by itself. A board that is late leaves steps out; one
  that was off joins at the step the clock says, without being told;
- each message is sent once. The solver gets every message when it comes and computes with the newest it has;
- a board waits at most `wait_ms` for its neighbours' messages of the same step, and not at all for a neighbour it has not heard
  for a second;
- with `log` a board publishes after each step which messages its solver got, in their order, and the checksum of its prediction. A
  computer computes the step again from all boards' records (`dyne_split::motion::replay`), and must get the same bits;
- it needs a solver with `dyne_by_clock` and `dyne_set_step`. The other solvers keep the synchronous mode.

Tried with the firmware's own C code, six processes on one PC with the areas above (`node-esp32/host_run/tests/clock.rs`): 20 %
of the messages lost, the others up to 150 ms late, one corner board off for 2 s and back. All boards kept to 10 steps per second, and
all 340 recorded steps had the same bits when computed again. The PC is much faster than a board, so this says nothing about time.

On a board a step has to hold: `wait_ms`, the sensor, sending, and the computation above. With 10 ms of waiting, the limit of 700
rows leaves 23 to 44 ms for the sensor and the radio.

## The other ways

| Way | Estimate for the slowest board's step | Same bits as the PC | Why not, or not now |
|---|---|---|---|
| Full search in the module | 1.4 to 1.6 s | yes | 15 times too slow |
| **Short search with a limit of 700 rows** | **46 ms (to 67)** | yes | chosen |
| Whole numbers instead of `f32` or `f64` | no further gain | yes | the figures above are for whole numbers already |
| WAMR's fast interpreter | 2.2 to 2.9 times faster on a PC | yes, on the PC | did not load on an ESP32 in 2026-11, cause unknown; can be tried again |
| Modules compiled ahead of time | not known | yes, on a PC | crashes at the first call on this chip (five attempts, 2026-08-07). Other chips (RISC-V) are not those of the demonstration |
| The search as an operation of the firmware in C, called by the module | not known, no native time was ever measured | only if the C code is tested for it | modules have no imports today; this would change the contract between modules and firmware, so it is not done here |
| Two boards per area | less than half only if what moves is spread over both | yes | what moves is often in few patches, which one board then has; twice the boards, more messages |

## Not known

The time on a real board. `scripts/hwday_parts.py` measures it on 2027-01-12 with three boards: the case `motion` (50 steps, at
most 700 rows) and `motionfull` (10 steps, every shift in full). The solver makes its own moving picture for this, no
sensors are needed, and the checksums show whether the boards have the bits of the PC. `motion` also says how many of the neighbours'
messages come within 10, 20, 30 and 50 ms, which tells how long a board by the clock should wait. That is with three boards in a row, at
most two neighbours each, and without the error of the synchronised clocks; the demonstration has up to five neighbours. Also open:

- steps by the clock on real boards. While a board computes, messages wait in a queue of 6 (lwIP's default), and five can come from
  the neighbours, more if some are late: the queue should be longer;
- the map from real sensors as the input, and the global model on the PC, which is oersted's.
