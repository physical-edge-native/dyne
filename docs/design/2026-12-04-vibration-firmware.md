# Vibration field on the devices: how the firmware samples, computes and exchanges

- Date: 2026-12-04
- Issue: #202 (step 2: firmware). Follows `docs/design/2026-12-03-vibration-field.md` (what is measured and checked)
  and the device-side parts in `crates/vib-core` (#261) with the simulated floor (#262).
- Status: design, written before the firmware code. The choices below are inside #202's scope (level 0); the one
  that touches a contract is an **addition** under pena-meta `decisions/2026-11-28-appending-to-the-solver-interface.md`
  (new configuration keys and output indices in the solver interface, nothing changed or removed).
- Written by an AI assistant (Claude Code).

## Question

Step 3 showed, in the simulator, that band energies per window and a fit among neighbours locate taps within the
tolerance. Step 2 has to make the same computation run on the ESP32 devices, with the same bits as on a PC, inside
the limits of the existing firmware (`node-esp32`): one WebAssembly solver per device, internal RAM that is already
tight (#82, #117), and about one MQTT message per second per device (#114).

## What the firmware already has

- `dyne_imu.c` reads the LSM6DSOX FIFO every `batch_ms`, at output data rates up to 833 Hz, time-stamps every sample
  with the synchronised clock, and keeps the last 256 samples in a ring (about 6 KB).
- `node_v2.c` (`feed.imu`) hands samples to the solver before each step through `dyne_imu_push(t_us, ax, ay, az,
  gx, gy, gz)`, waiting until the solver's `dyne_imu_need_until_us()` (at most 300 ms), in batches of 32.
- Neighbour exchange is the solver's `IFACE_BAND` messages through the mailbox, as for the IMU fusion solver
  (`crates/imu-fusion-actor`, quantity `QTY_INERTIAL`).
- A replay record (`replay.log`) stores every sample handed to the solver, so a PC can feed the same samples to the
  same WebAssembly file and compare outputs bit for bit (as the IMU and room-shape records do).

## Decision 1: a WebAssembly solver `vib-actor`, built on `vib-core`

The vibration computation runs as a new WebAssembly solver `crates/vib-actor`, with the interface of
`imu-fusion-actor` (the `field2d` entry points plus `dyne_imu_push` and `dyne_imu_need_until_us`), so `node_v2.c`
runs it with **no firmware change to the solver path**: `feed.imu` already exists. Inside, it uses `vib-core`
(`Bands`, `locate`) unchanged.

Why not C in the firmware: the same bits on the device and the PC are the project's acceptance rule, and the
WebAssembly route gives it for free (the PC runs the same `.wasm`). A C port would need its own bit-for-bit check
against `vib-core`.

A device runs one solver, so during a vibration run the fusion solver is not running. The vertical axis is taken
from the mean acceleration over the first windows (the axis closest to gravity), which needs no orientation solver.

## Decision 2: timing — 833 Hz samples, 0.05 s steps, 0.25 s windows

- Accelerometer at **833 Hz**, `batch_ms` = 100 (83 samples per FIFO read, within the firmware's limit of 120).
- Solver step **dt = 0.05 s**; a window is **5 steps** (0.25 s, about 208 samples).

The step is shorter than the window so that the 256-sample ring (0.31 s at 833 Hz) never overflows between two
`feed.imu` calls, without enlarging it in internal RAM. Samples are assigned to windows by their synchronised time
stamp, as the fusion solver assigns them to epochs.

## Decision 3: what is exchanged, and with whom

Every step, each device sends to its face neighbours (`IFACE_BAND`, `QTY_INERTIAL`) the result of its **last
finished window**: window number, the three band energies, peak, onset time, and the same values it last received
from its other neighbours (one hop of relay). After two steps each device holds the values of its whole 3 × 3
neighbourhood (diagonal devices included), which is what the fit in the simulator used. This stays inside the
solver's own message payload; the wire format is unchanged.

The fit runs only on a device whose energy is the largest in its neighbourhood **and** that saw an onset in the
window. Taps are rare, so the fit costs nothing most of the time.

Publishing: once per second, one message with the last four windows (energies, peak, onset) and, when a fit ran,
its position and residual, within #114's limit.

## Decision 4: make the fit cheap enough for an interpreted solver

The devices run WebAssembly in WAMR's interpreter (ahead-of-time compilation for Xtensa is open in #74). A
full-grid fit over a 3 m × 3 m area at 0.05 m is about 3,700 candidates × 9 devices × 2 logarithms; interpreted, that
can take a large part of a second. Changes to `vib-core` before the actor (each kept bit-exact against the
simulator's result):

1. take `log E` once per device, not once per candidate;
2. use `log r = ½ · log r²` and drop the square root;
3. search coarse to fine: 0.2 m over the neighbourhood, then 0.05 m around the best coarse candidate.

Item 3 changes which candidate is found in rare cases, so the simulator check (#262) is re-run with it and must still
pass its 0.25 m tolerance. The time of one fit is measured on a device (step 4 or the bench firmware) and reported.

## What is checked

| Check | Where | Pass |
|---|---|---|
| `vib-actor` outputs equal `vib-core` called directly, for the floor samples of #262 | `scripts/ci-check.sh` (PC, WebAssembly through `wasmtime` or `wasmi`) | bit for bit |
| Neighbourhood-only fit (3 × 3 around the loudest device, after relay) on the simulated floor | `crates/dyne-native/tests/vibration_floor.rs` | every tap within 0.25 m |
| Coarse-to-fine search gives the same pass | same test | every tap within 0.25 m |
| Device output equals the PC replay of its record | step 4 (hardware), replay as for #161 | bit for bit |
| One fit on a device takes less than one step (50 ms) | step 4 or bench firmware | measured and reported |

## Options considered

- **C code in the firmware** for the filters and the fit: faster, but a second implementation to keep bit-exact;
  not chosen.
- **A larger ring (1,024 samples) and dt = 0.25 s**: one step per window, but about 18 KB more internal RAM on
  devices that already run short (#82, #117); not chosen.
- **Face neighbours only, no relay**: simpler, but a corner device sees only 3 values and the centre 5; the
  simulator's fit used 9. Kept as a fallback if the relay costs too much; the test above would then be re-run with
  face neighbours only.
- **Running fusion and vibration in one solver**: one solver per device is the firmware's rule today; a combined
  solver can come later if both are needed in the same run.

## Next steps

1. `vib-core`: the three speed-ups of Decision 4, with the floor test re-run.
2. `crates/vib-actor` and its CI check against `vib-core`.
3. The solver-interface addition (`abi::vib` configuration keys and `dyne_get` indices) in the same pull request
   as the actor, stated as an addition per the 2026-11-28 decision.
4. Hands-on step 4, after the coordinator's hardware-day planning and a check of the equipment list in dyne-private.
