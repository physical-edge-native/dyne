# Figures and numbers, with their sources

This page lists the figures and numbers that summarise what Dyne can do today. For each one it gives the script that
regenerates it, the record or check it comes from, whether it is from the simulator or from hardware, and its date.
Items that are not ready say why. The list is kept for issue
[#204](https://github.com/physical-edge-native/dyne/issues/204).

!!! note "How this page was made"
    Prepared by an AI assistant (Claude Code) on 2026-12-06 from the repository's records, checks and merged pull
    requests. It only collects numbers that are already published elsewhere in the repository; each row links to
    where the number is defined. Numbers from open pull requests are marked as such and may change before they merge.

## Summary

| Item | Simulator | Hardware |
|---|---|---|
| How the room twin grows | ready | ready (time to complete) |
| Coverage against the number of devices | in review | not run |
| Wall error before and after angle calibration | in review | before only (no calibration yet) |
| Cost and time of a room twin | ready (estimates and measured times, per row) | – |
| Boundary figure | ready | – |
| Latency, jitter and throughput of a cooperative run | – | not run |
| IMU fusion | ready (replay through the solver) | recorded and analysed on a PC; on-device fusion not run |
| Vibration map (tap location) | ready (numbers, no figure yet) | not run |
| Error bound with learned regions | ready | not run |
| Policy inference time on an ESP32-S3 | – | not run |
| Room as MJCF in MuJoCo | ready | – |
| A device leaving and rejoining | ready | not run |

## Items

### How the room twin grows

- **Simulator** (2026-11, [#157](https://github.com/physical-edge-native/dyne/issues/157)): snapshots, animation and
  coverage curve of a furnished room with a moved box, on [How the room twin grows](twin-growth.md).
  Figures `img/twin-growth-snapshots.png`, `img/twin-growth.gif`, `img/twin-growth-curve.png`, made by
  `scripts/twin_growth.py` from a `dyne-sim2d` run (command on that page).
- **Hardware** (2026-11-21 run, [#161](https://github.com/physical-edge-native/dyne/issues/161)): time until the room
  shape is complete, **320 s** from the start of the run by the criterion written before measuring; final coverage
  84.85 % of the visible surfaces (112 of 132 samples at 0.1 m). Script `scripts/room_shape_completion.py` on the 67
  shape exports of the run (published in [#251](https://github.com/physical-edge-native/dyne/pull/251), scored in
  [#252](https://github.com/physical-edge-native/dyne/pull/252)). The 80 s at which coverage stopped falling below
  83.3 % is a reference value only, and is to be stated together with the 320 s result (maintainer's decision,
  2026-12-02, in #161).

### Coverage against the number of devices

- **Simulator: in review** ([#275](https://github.com/physical-edge-native/dyne/pull/275), issue
  [#200](https://github.com/physical-edge-native/dyne/issues/200)). `dyne-place` plans N devices; on the measured
  2026-11-21 room, the shape run on the planned scenes covers 53.7 / 86.8 / 95.6 / 98.5 / 99.3 % with 1 / 2 / 3 / 4 / 6
  devices. No figure yet.
- **Hardware: not run.** Needs the hands-on step of #200 (10–16 devices in the room).

### Wall error before and after angle calibration

- **Hardware, before calibration** (2026-11-21): computed walls 49 mm from the measured walls on average (max 100 mm),
  83 % of the visible surfaces; 7.7 mm in the simulator with the same placement. Source:
  [A real room, end to end](../tutorials/real-room.md) ("Accuracy, honestly").
- **Simulator: in review.** Angle errors injected ([#273](https://github.com/physical-edge-native/dyne/pull/273)) and
  calibrated against a known target ([#274](https://github.com/physical-edge-native/dyne/pull/274)), issue
  [#153](https://github.com/physical-edge-native/dyne/issues/153): `scripts/yaw_error_sweep.py`, with and without
  `--calibrate`. dyne-sim2d's own metric, not the one behind the 7.7 mm above.
- **Hardware after calibration: not run** (step 3 of #153).

### Cost and time of a room twin

- [What a room twin costs and how long it takes](room-twin-cost.md) (2026-11-27,
  [#196](https://github.com/physical-edge-native/dyne/issues/196)). Each row says whether it is measured or estimated.

### Boundary figure

- `img/boundary.png`, made by `scripts/boundary_figure.py` (2026-12-02,
  [#195](https://github.com/physical-edge-native/dyne/issues/195)); shown in [How it works](../concepts.md). The
  geometry it draws is checked against fixed values in `scripts/ci-check.sh` step 26.

### Latency, jitter and throughput of a cooperative run

- **Not run.** The firmware side of the run log is merged ([#169](https://github.com/physical-edge-native/dyne/pull/169)); the measurement
  is the hands-on part of [#167](https://github.com/physical-edge-native/dyne/issues/167).

### IMU fusion

- **Hardware record, analysed on a PC** (2026-11-21, seven devices on one board): [IMU fusion on hardware](imu-2026-11-21.md).
  Figures `img/imu-static-gain.png` and `img/imu-node232-drift.png`, made by
  `measured/2026-11-21-siteA-imu/tools/figs.py` from that record.
- **Simulator:** the record replayed through the fusion solver (`scripts/imu_record_replay.py`, CI step 20b), on the
  same page.
- **On-device fusion: not run** ([#194](https://github.com/physical-edge-native/dyne/issues/194), hands-on).

### Vibration map (tap location)

- **Simulator** (2026-12-05, [#202](https://github.com/physical-edge-native/dyne/issues/202)): on a simulated
  4 m × 4 m floor with 3 × 3 devices 1.5 m apart, 10 fixed taps are located within 0.25 m (worst 0.112 m), and the
  samples are identical over 1, 4 and 9 patches. Test `crates/dyne-native/tests/vibration_floor.rs`
  ([#262](https://github.com/physical-edge-native/dyne/pull/262), [#264](https://github.com/physical-edge-native/dyne/pull/264)).
  The device-side solver is in review ([#277](https://github.com/physical-edge-native/dyne/pull/277),
  [#278](https://github.com/physical-edge-native/dyne/pull/278)). **No figure yet** (a map of located taps against
  true taps would come from the same test's output).
- **Hardware: not run.**

### Error bound with learned regions

- **Simulator and proof** ([#197](https://github.com/physical-edge-native/dyne/issues/197), closed): the bound "error
  after n steps ≤ initial error + n·δ" for classical and learned regions mixed, in 1D, 2D and 3D, on
  [Theory](../theory.md). Checked in `scripts/ci-check.sh` step 23 (`theory/guarantee/residual_bound.py`, and a mixed
  run of `dyne-sim --wasm-node`). No figure yet.
- **Hardware: not run** ([#203](https://github.com/physical-edge-native/dyne/issues/203), hands-on).

### Policy inference time on an ESP32-S3

- **Not run.** The bench firmware builds
  ([#253](https://github.com/physical-edge-native/dyne/pull/253), [#254](https://github.com/physical-edge-native/dyne/pull/254));
  the timing is the hands-on part of [#156](https://github.com/physical-edge-native/dyne/issues/156).

### Room as MJCF in MuJoCo

- `dyne-mjcf` writes the room shape as an MJCF file; the tutorial room and the 2026-11-21 room load in MuJoCo in CI
  ([#193](https://github.com/physical-edge-native/dyne/issues/193), [#209](https://github.com/physical-edge-native/dyne/pull/209)).
  See [Connecting to other tools](../connect.md#mujoco-mjcf). No figure yet.

### A device leaving and rejoining

- **Simulator:** leave and rejoin in `dyne-sim2d` with the rules decided on 2026-11-28 (two modes); merged in
  [#219](https://github.com/physical-edge-native/dyne/pull/219), [#220](https://github.com/physical-edge-native/dyne/pull/220)
  and [#226](https://github.com/physical-edge-native/dyne/pull/226).
- **Hardware: not run.** The firmware part ([#225](https://github.com/physical-edge-native/dyne/pull/225)) needs a
  build on the maintainer's PC, then the hands-on test [#144](https://github.com/physical-edge-native/dyne/issues/144).

## Not done yet on this page

- Slide-size versions of the figures (16:9, large fonts) in `img/report/`: step 2 of #204.
- Video clips: step 3 of #204 (hands-on).
