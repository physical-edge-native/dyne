# pps-recorder: measure how closely device clocks agree, without a logic analyzer

A spare ESP32 records the PPS edges of up to 6 devices under test. "PPS" here means a pin each device toggles at
every whole second of its synced clock. The recorder takes the place of the logic analyzer in the clock-spread
measurement (issues #154 and #291).

**Status:** written and checked without hardware. It has not been built with ESP-IDF or run on a board yet.

## How it works

- **Devices under test.** Each device runs `node-esp32` in its PPS test mode (`dyne_timesync.c`): it toggles a pin
  at every whole second of its synced clock, high on even seconds and low on odd ones.
- **Capture.** Each device's pin goes to one input of the recorder. The recorder latches every edge in hardware with
  the ESP32's MCPWM capture units, which count the 80 MHz APB clock (12.5 ns per tick). Interrupt latency does not
  enter the timestamp.
- **Output.** It prints one line per edge over USB: `E,<input>,<level>,<t_ns>`.
- **Common timebase.** Inputs 0–2 use MCPWM group 0 and inputs 3–5 use group 1, and each group has its own capture
  timer. Every 10 s, at a moment with no edges, the recorder catches both timers in software back to back
  (group 0, group 1, group 0 again). It prints the offset as a `#CAL` line and moves group 1's edges onto group 0's
  timebase. `catch_ticks` in that line is the time between the two group-0 catches. It should be small and steady
  (tens of ticks); `off_ticks` should stay constant.
- **Wi-Fi** stays off, so nothing else runs on the recorder.

The recorder's own crystal error (tens of ppm) changes one second by tens of µs. Edges of the same second are
compared against each other, so it adds about 1 ns to a spread of 1 ms.

## Wiring

| Recorder input | GPIO (ESP32-DevKitC-VE) | Connect to |
|---|---|---|
| 0 | 4 | reference device's PPS pin (see "More than 6 devices") |
| 1 | 16 | device's PPS pin |
| 2 | 17 | device's PPS pin |
| 3 | 18 | device's PPS pin |
| 4 | 19 | device's PPS pin |
| 5 | 21 | device's PPS pin |
| GND | GND | every device's GND |

- **Wires.** Use female–female jumper wires between the DevKitC-VE pin headers.
- **Unused inputs** have pull-downs, so they stay quiet.
- **Wire lengths.** Keep them roughly equal. 1 m of wire delays an edge by about 5 ns, which is negligible.
- **PPS pin.** The devices' PPS pin is `CONFIG_DYNE_PPS_GPIO` in `node-esp32`, or `pps_gpio` in the time-sync
  configuration.

## More than 6 devices

One recorder watches up to 6 devices. To cover 16 devices at once, use **3 recorders** that share one reference
device:

- the reference device's PPS pin goes to input 0 of all three recorders (one pin can drive three inputs);
- each recorder's inputs 1–5 take 5 other devices: 3 × 5 + 1 = 16;
- all recorders share ground with all devices.

How the logs are merged:

- **Per-recorder offsets.** Every edge is measured against the reference edge of the same second, on the same
  recorder. The three recorders' clocks never need to agree.
- **Matching seconds.** The seconds are matched across recorders by the PC's time on each line, which
  `scripts/pps_record.py` adds. This needs the PC to be within about 0.5 s of the devices. It is, because the
  devices sync to the PC.

The alternative is several runs with one recorder: keep the reference device on input 0 and change the other 5.
Offsets against the reference device can then be compared across runs. The per-second spread, however, covers
only the devices of one run.

## Build and flash (PC with ESP-IDF 5.5)

```
cd pps-recorder
idf.py set-target esp32
idf.py build
idf.py -p COM5 flash
```

## Record

Run one logger per recorder, at the same time, on the PC that serves the devices' time:

```
python scripts\pps_record.py --port COM5 --out rec1.txt --seconds 900
python scripts\pps_record.py --port COM6 --out rec2.txt --seconds 900
python scripts\pps_record.py --port COM7 --out rec3.txt --seconds 900
```

Before recording, turn on the PPS test mode on the devices (`"pps":true` in the time-sync configuration). Keep the
devices' `tsync` reports as well: their `late_max_us` is each device's own delay in driving its pin.

## Analyse

```
python scripts\pps_analyze.py --recorder rec1.txt                       (one recorder: channels R0..R5)
python scripts\pps_analyze.py --recorder rec1.txt rec2.txt rec3.txt     (merged: channels REF, F<k>R<i>)
```

Add `--names F0R1=3,F0R2=5,...` to label the channels with device numbers, and `--out spread.csv` for the
per-second table. The output gives the spread between devices (median, 95th and 99th percentile, maximum) and each
device's mean offset.

## Checked without hardware

`scripts/ci-check.sh` step 41 runs three checks:

- a host test of `main/pps_core.c` (32→64-bit unwrapping, the timer offset, ticks to ns, the line format);
- a syntax check of `main/main.c` against the stub headers in `scripts/fw-stubs/`;
- `pps_analyze.py --selftest`, which covers one recorder and three recorders merged on synthetic logs: 16 devices,
  per-recorder crystal errors, PC-time lag, one late start and one lost edge.

## To confirm on the first run

- **`#CAL` lines must appear.** The design assumes that a software catch raises the same capture interrupt as an
  edge. If no `#CAL` line appears, edges are not printed (the offset is unknown).
- **Before connecting devices,** run the recorder for a minute with one device's PPS pin wired to input 0 and
  input 3 together. The two inputs should agree within a few ticks. This checks the offset between the timers.

*Written by an AI assistant (Claude Code).*
