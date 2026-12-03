# A vibration field from cheap accelerometers: what devices measure, how neighbours combine it, what is checked

- Date: 2026-12-03
- Issue: #202 (step 1 of 4: the design record)
- Status: design, written before any code or measurement. Choices inside #202's scope are decided here (level 0).
  The numeric pass statement for the **hardware** run (step 4) is a **proposal for the maintainer**; the hardware
  run reports the numbers either way.
- Written by an AI assistant (Claude Code).

## Question

Can a handful of microcontrollers with cheap accelerometers, placed on a floor or a beam, build a map of where and
how strongly the structure vibrates, exchanging values only with their neighbours and without a central computer
doing the computation? The smallest useful result (#205, goal 5) is **locating taps on a floor**.

## What exists, and the limits

- Accelerometer: LSM6DSOX on each device (the 2026-11-21 set of 7). The firmware (`node-esp32/main/dyne_imu.c`)
  already supports output data rates of 12.5, 26, 52, 104, 208, 416 and 833 Hz, reads the sensor's FIFO every
  `batch_ms`, and time-stamps every sample with the synchronised clock. Its default is 104 Hz; the 2026-11-21 run
  used a low rate. At 833 Hz the FIFO limit (`batch_ms × odr / 1000 ≤ 120`) allows `batch_ms` up to about 140 ms.
- Publishing: about one MQTT message per second per device (#114). Raw samples at hundreds of hertz therefore cannot
  be streamed to a PC for every device; the computation on the samples must happen on the device.
- Clock agreement after time sync: target about 1 ms, not yet measured (#154).
- Solvers: `crates/wave2d-actor` (2D wave equation, split over devices bit for bit, absorbing outer faces, a Gaussian
  initial displacement at a chosen point) and `crates/imu-fusion-actor` (orientation from the IMU).

## Decision 1: what each device measures

Each device samples the accelerometer at **833 Hz** (the sensor's highest rate the firmware supports; its Nyquist
frequency, about 416 Hz, covers the few-hertz to few-hundred-hertz range of footsteps, taps and machines) and, per
**window of 0.25 s**, computes on the device:

1. **Band energies**: the mean square of the vertical acceleration (the axis closest to gravity, chosen from the
   fused orientation; the mean over the window is removed) after three band-pass filters: about 5–30 Hz, 30–100 Hz
   and 100–350 Hz. Each filter is one second-order section (biquad) with fixed coefficients in double precision, so the
   same samples give the same bits on the device and on the PC.
2. **Peak and onset**: the largest absolute band-passed sample in the window, and the synchronised time of the first
   sample whose magnitude exceeds a threshold (a multiple of the noise level measured while the floor is still).

That is 3 + 2 numbers per window. A device exchanges them with its neighbours every window and publishes them
once per second (four windows in one message), within the limit of #114.

Why 0.25 s: a tap rings down in tens of milliseconds, so one tap falls in one window; four windows per second keep
publishing at one message per second.

## Decision 2: how neighbours combine it

Two products, both computed from neighbours' values only:

- **Tap location by energy (primary).** A device whose energy in a window is the largest among itself and its
  neighbours fits a source position to its own and its neighbours' energies, with a decay model
  E(r) = A · r⁻ᵖ (p = 1 for an undamped 2D wave, from geometric spreading; fitted when damping is significant),
  by least squares on log E over a small grid of candidate positions inside the hull of the devices involved.
  This needs **no tight clock agreement**, only the device positions (given by the PC, as for the room twin).
- **Tap location by time of arrival (secondary).** The same device also fits the onset times
  (time difference of arrival). Bending waves in floors travel at roughly hundreds of metres per second and are
  dispersive, so with devices about 1 m apart the differences are a few milliseconds, the same order as the clock
  agreement target. This product is reported, and compared with the energy fit, but is not the pass criterion
  until #154 measures the clock agreement.
- **The vibration map.** Band energies are interpolated between devices (inverse-distance weighting over the
  device's neighbourhood) for display. Each device computes the map over its own area from its neighbours' values,
  as the room twin does for its own block.

The fit runs as a WebAssembly solver (a new small crate), so the same bits run on the device and on the PC.

## Decision 3: what is checked

### In the simulator (step 3, in `scripts/ci-check.sh`)

A synthetic floor: `wave2d-actor` on a square of 4 m × 4 m with absorbing outer faces; a tap is the Gaussian initial
displacement (`IC_GAUSS`) at a chosen point; devices are 9 points in a 3 × 3 layout, 1.5 m apart. The vertical
acceleration at each device is the second time difference of the displacement at the nearest grid point, sampled at
833 Hz; the device-side computation of Decision 1 and the fit of Decision 2 run on these samples.

Pass criteria, written before the first run:

1. **Bit for bit**: the band energies and the located position are identical when the floor is split over 1, 4 and
   9 devices (the wave solver is already bit-exact across splits; this checks the new parts stay so), and identical
   between the solver run natively and as WebAssembly.
2. **Location**: for 10 tap positions inside the hull of the devices (fixed list, written into the test),
   the energy fit locates every tap within **0.25 m** (one sixth of the device spacing).
   Reason for the tolerance: the candidate grid of the fit is 0.05 m, the floor grid is 0.02 m, and the decay model
   is exact for this undamped floor apart from the near field of the Gaussian, so a larger error would show a mistake
   in the fit, not a limit of the method. Taps outside the hull are reported but not checked.
3. **Noise**: with Gaussian noise added to the samples (from the deterministic random generator in `dyne-core`) at the
   level of the sensor's data sheet, the location error is reported for the same 10 taps; the check is only that it
   is computed deterministically (same seed, same bits).

The simulated floor is a membrane (non-dispersive 2D wave), not a plate; real floors carry dispersive bending waves.
The simulator checks the computation, not the physics of a real floor. That gap is what step 4 measures.

### On hardware (step 4, `hands-on`)

Devices on a floor or beam at measured positions; taps with a small hammer or a dropped weight at about 10 marked
points; one running machine. Recorded under `measured/` with the MAC addresses replaced by placeholders.

Proposed pass statement (for the maintainer): **the energy fit locates taps inside the hull within half of the device
spacing** for at least 8 of 10 marked points. If it does not, the measured errors are reported as a limit of
cheap accelerometers on that floor (a first-class result, as in the project's rules).

## Options considered

- **Stream raw samples to a PC and locate there.** Rejected: it needs hundreds of messages per second per device
  (the limit is about one, #114), and the PC would become the standing computer, against the project's design.
- **Nudge a 2D wave model toward the readings (#102)**: keeps a time-resolved wave field in step with the sensors.
  Not chosen for #202: the devices would have to exchange border values at the wave's time step (milliseconds), and
  a membrane model does not match a floor's bending waves. It stays the subject of #102.
- **Time of arrival as the primary method.** Not chosen until #154 measures the clock agreement: a 1 ms clock error
  at a few hundred metres per second is tens of centimetres of location error before any other error.
- **One energy per window without bands.** Simpler, but footsteps, taps and machines differ mainly in frequency;
  three bands cost three biquads per sample, which is small next to the device's budget.
- **Interpolation by a diffusion solve (the heat solver at steady state) instead of inverse-distance weighting.**
  Possible later; inverse-distance weighting needs no iteration and is enough for display.

## Risks

- The sensor's noise may hide footsteps on a stiff floor; taps with a hammer are well above it. The simulator's noise
  check and the hardware's still-floor record measure this.
- Mounting with double-sided tape changes the response above a few hundred hertz; the top band may be unreliable.
- At 833 Hz, the IMU ring buffer passed to the fusion solver (256 samples) covers about 0.3 s; the window of 0.25 s
  fits, but the fusion solver's input rate changes and must be checked in step 2.

## Next steps

Step 2 (firmware: 833 Hz, filters and window quantities on the device), step 3 (simulator and CI check) and the
`hands-on` step 4, as listed in #202.
