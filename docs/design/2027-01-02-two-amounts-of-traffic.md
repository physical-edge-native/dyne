# Two amounts of traffic, counted by the same rule

- Date: 2027-01-02. Issue #597. Written by an AI assistant (Claude Code). Decided by the maintainer: two amounts are compared, and the first one has the
  term for what devices work out from their sensors. Decided by the coordinating session: the rule for declared raw readings (below).

## The two amounts

Both are in bytes per second, in total and for every network (`traffic` in `plan.json`).

| Amount | What it is |
|---|---|
| The traffic when divided | `raw_sensor` + `interface` + `summary` + `sensor_input` (`TrafficRow::divided`) |
| The traffic when collected on one device (calculated) | `centralized_baseline`. The fastest device does the same work alone. No run sends this |

- `raw_sensor` is 0: a step that reads a sensor is placed on the sensor's device, so raw sensor data is never sent to another device.
- `sensor_input` is what a device works out from its own sensor and sends to the device that owns the place the sensor sees. The input
  has to declare it (`reads` in a places file, `deliveries` in a `.dcg` file).

`dyne partition` prints the two where a plan knows of sensors.

## What is collected

For every device with a sensor, unless it is the collecting device itself:

- **Its raw readings are declared:** these, and nothing else of its sensor. One device that has the readings can work out the rest.
- **Only values worked out from them are declared:** these, since the one device owns every place.

The first line holds also where the readings are fewer bytes than what is worked out from them.

**Why not both.** They would count the same sensor twice and make the collected amount too large, in favour of dividing.
Another way would be the smaller of the two. It was not taken: with declared readings the amount is then no longer what the
input says is read.

**A limit.** The rule goes by device. If a device has two sensors, with readings declared for one and only worked-out values for the other, the
second one is not in the collected amount, which is then too small. That is never in favour of dividing.

## An example, by hand

Four places in a line, 10 updates per second, 8 bytes per value. Board `a` has places 0 and 1, `b` has 2 and 3. `a` says 5 bytes about place 0
and 3 about place 2, `b` 4 about place 1 and 6 about place 3. Another computer is the fastest device.

| Bytes per second | |
|---|---:|
| Between the parts: 2 x 8 x 10 | 160 |
| From the sensors to the other board: (3 + 4) x 10 | 70 |
| **When divided** | **230** |
| **When collected on one device**, only worked-out values declared: 18 x 10 | **180** |
| the same, and `a` declares 100 bytes of readings per update: (100 + 10) x 10 | 1,100 |
| the same, and `a` declares 2 bytes of readings per update: (2 + 10) x 10 | 120 |

Dividing sends more in two of these three cases. `crates/dyne-split/tests/sensor_input.rs` has all of them.
