# Energy of sending a bit and of a computation on the ESP32, measured with a multimeter

- Date: 2026-12-11
- Status: design, written before any measurement (issue #308; the hardware run is #247)
- Context: the maintainer's decisions of 2026-12-11 (pena-meta `decisions/2026-12-11-dyne-as-partitioning-library.md`,
  `2026-12-11-effect-studies-first-comparisons.md`) put dyne's effect study first. It starts with the energy of sending
  one bit against the energy of one computation on the device, so that the simulators' counts (bytes sent, steps
  computed) can be turned into energy. In December and January no equipment is added. The only instrument for
  current in the equipment list is a multimeter.
- Written by an AI assistant (Claude Code). The decisions it records are level 0 (method); buying an instrument
  stays the maintainer's decision in #247.

## Decision

Measure **steady states**, not single events. A multimeter cannot follow a Wi-Fi transmission (about a millisecond).
It can read the average current of a board that repeats one action at a fixed rate for a minute or more. The energy
of one action is the difference between two steady states, divided by the actions per second:

    E_action = V × (I_with − I_without) / (actions per second)

- **The board** is one ESP32-DevKitC-VE at 240 MHz, the devices' board. The firmware is `node-esp32` with a mode that
  holds each state below. That mode is a separate issue; it reports its own rates over the serial port.
- **States**, each held at least 60 s, in a shuffled order, three times. The bracketed letters name the state.
  - **S0, idle baseline:** Wi-Fi connected to the access point with power saving off, as during a run; the CPU idle.
  - **S1a / S1b, sending:** S0 plus UDP messages sent at a fixed rate: payload 256 bytes at 200 per second, and
    1024 bytes at 50 per second. That is the same bytes per second at two message sizes, which separates a cost per
    message from a cost per bit: `E_msg = a + b · bits`.
  - **S2, computing:** S0 plus a solver step repeated without pause. The step is the wave2d device build on a
    41 × 41 patch, whose instruction count per step is known (about 348,000; `recfuel --mix`, #295).
  - **S3, computing without the radio:** S2 with Wi-Fi off. It checks that the radio's idle cost cancels in
    S2 − S0.
- **Readings:** the multimeter in series with the board's supply. In each state, 12 readings 5 s apart after a 10 s
  settling time. The record keeps every reading, their mean and standard deviation, and the board's own reported
  rates (messages sent, retries, steps per second).
- **Supply voltage:** with one multimeter, the voltage at the board is read in a separate pass for each state. The
  meter's burden voltage (its shunt drops a few tenths of a volt at a few hundred mA on low ranges) changes the
  board's supply, so the range used and the voltage seen are recorded.
- **Supply path:** the board's own power input with the meter in series. Which path depends on what is on hand, and
  the maintainer chooses it in #247:
  - a spare USB cable with the 5 V line opened onto the meter's leads;
  - a battery pack on the 5 V pin, as in the October experiment with batteries;
  - a bench supply if one is listed.

  No soldering on the board.

## What the result is

From the states above:

- `E_bit`, the energy per bit sent, from S1 − S0 and the bits per second;
- `E_msg = a + b · bits`, from S1a and S1b;
- `E_step` from S2 − S0, and `E_instr = E_step / instructions per step`;
- **the ratio:** how many bits the energy of one step pays for (`E_step / E_bit`), and how many WebAssembly
  instructions the energy of one bit pays for (`E_bit / E_instr`).

Each is reported with its uncertainty: the spread of the readings, the meter's stated accuracy and resolution for
the range used, and the supply voltage. A difference smaller than three times the meter's resolution is reported as an
upper bound, not as a value.

**Hypotheses, written before measuring:**

- **H1.** S1 − S0 is large enough to measure with a multimeter, at least ten times the resolution of the range used.
- **H2.** The per-message part `a` is not negligible against `b · bits` for Dyne's messages. Border messages are tens
  to hundreds of bytes, so sending fewer, larger messages saves energy beyond the bytes saved.
- **H3.** S3 − S0(without Wi-Fi) equals S2 − S0 within the uncertainty, so the step's energy does not depend on the
  radio being on.

None of these is a pass condition for Dyne; each is recorded as held or not held. The ESP32 datasheets give the
expected currents per radio mode ("current consumption depending on RF modes", "modem-sleep" tables). The record
quotes the revision used next to the measured values.

## Limits (recorded, not measured)

- **No single events.** There is no shape of one transmission, and no peak current. Rates are fixed, so the cost of
  the radio waking up between sparse messages is not seen. The power-saving modes are left for later.
- **Board, not chip.** The DevKitC's USB-to-serial chip, regulator and LED are included. Espressif notes that a
  development board is not suited to measuring a module's own consumption. What is measured is what Dyne's devices
  actually draw.
- **One radio setting.** One access point, one channel and one distance; retries are counted but not controlled.
- **One board.** Only the ESP32. The ESP32-S3 and C5 are not measured in December and January (the decision's limit
  on devices other than the ESP32).

## How it is used

The simulators already count bytes sent and steps per device (dyne-sim, dyne-sim2d, `recfuel`). With `E_bit`,
`E_msg` and `E_step`, those counts become energy with error bars. This lets the effect studies compare splits by
energy as well as by data sent and delay. The conversion and its uncertainty go into the effect-study code, not
into this record.

## Alternatives considered

- **Buy a current logger** (PPK2, Joulescope, Otii; options in #247). It sees single events, but needs new equipment,
  which is excluded until February. It is still the better instrument for the transmission's shape.
- **A current-sense board read by a second ESP32.** Also new equipment.
- **Datasheet values only.** They are chip-level, list currents rather than energies per action, and leave out the
  board. Recorded as the comparison, not as the result.
