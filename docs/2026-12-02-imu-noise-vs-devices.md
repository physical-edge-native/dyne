# Noise of the fused angular rate against the number of devices (2026-11-21 record)

Written by an AI assistant (Claude Code) on 2026-12-02 for GitHub issue #240. No new hardware: the numbers come from the
published record `measured/2026-11-21-siteA-imu/run2/imu_raw.csv`. Reproduce them with
`python scripts/imu_noise_vs_devices.py`, which `scripts/ci-check.sh` checks (step 28).

## Measure (fixed before computing)

- **Interval:** the still part of the run, 06:40:10–06:53:40 JST (`events.txt`), less 5 s at each end: 800 windows of
  1 s. This is the same interval and window as the PC analysis of 2026-11-21 (`docs-site/results/imu-2026-11-21.md`).
- **Per device:** in each window, its mean angular rate. Its zero offset (mean over the interval) is removed.
- **Fused value of n devices:** the mean of their offset-free window means, using only windows in which all n have
  samples. The devices sent at 12.5 Hz once a second, so a few windows have gaps: 690–757 of the 800 windows are used.
- **Noise:** the standard deviation of the fused value over the windows, per axis.
- **Which sets of devices:** every set of n devices for n = 1…7, 127 sets in all. The mean, minimum and maximum over
  the sets are reported.
- **Why the one-place mean stands for the fused output:** the fusion solver's output equals this mean within 1e-6 rad/s
  (`scripts/imu_record_replay.py`), about 20 times smaller than the smallest noise below.

## Result

Noise in 10⁻⁴ rad/s, the mean over all sets of n devices (the figure shows the range over the sets):

| n | sets | gx | gy | gz | gain against 1 device (gx, gy, gz) | √n |
|---|---|---|---|---|---|---|
| 1 | 7 | 0.594 | 0.608 | 0.607 | 1.00, 1.00, 1.00 | 1.00 |
| 2 | 21 | 0.420 | 0.439 | 0.435 | 1.42, 1.38, 1.39 | 1.41 |
| 3 | 35 | 0.341 | 0.365 | 0.358 | 1.74, 1.67, 1.70 | 1.73 |
| 4 | 35 | 0.294 | 0.321 | 0.311 | 2.02, 1.89, 1.95 | 2.00 |
| 5 | 21 | 0.262 | 0.292 | 0.279 | 2.27, 2.08, 2.17 | 2.24 |
| 6 | 7 | 0.238 | 0.271 | 0.256 | 2.50, 2.24, 2.37 | 2.45 |
| 7 | 1 | 0.219 | 0.255 | 0.237 | 2.72, 2.38, 2.56 | 2.65 |

![Noise against the number of devices, per axis](../figs/2026-12-02-imu-noise-vs-devices.png)

Data: `figs/2026-12-02-imu-noise-vs-devices.dat`.

## Against 1/√n, and where the noise is correlated

For each set, the noise expected if the devices' noise were independent is √(Σσᵢ²)/n, where σᵢ is each device's own
noise over the same windows. The ratio of measured to expected, averaged over the sets:

| n | gx | gy | gz |
|---|---|---|---|
| 2 | 0.998 | 1.007 | 1.000 |
| 4 | 0.988 | 1.035 | 1.004 |
| 7 | 0.973 | 1.089 | 1.011 |

- **gx and gz** follow independent noise. Their mean pairwise correlation is −0.005 and −0.001 (largest pair magnitude
  0.20 and 0.10). Seven devices lower the noise 2.72 and 2.56 times, against √7 = 2.65.
- **gy** is weakly correlated. Its mean pairwise correlation is +0.019, but single pairs range from −0.32 to +0.27.
  With 7 devices the noise is 9 % above the independent expectation, and the gain is 2.38 instead of 2.65. A common
  component, such as a real slow motion of the board or the floor about y, cannot be averaged away. This record cannot
  tell which; a second board in the same room would.
- **Spread between sets:** for one device the noise ranges from 0.50 to 0.91 × 10⁻⁴ rad/s, so the devices differ by
  almost a factor of 2. Which devices are in a set matters as much as how many for small n; the range narrows as n
  grows.

## Limits

- One record, one board, one room, 800 s, and the devices' 12.5 Hz output rate.
- Only the noise of 1 s means is measured here, not the drift over longer times.
- Results with the devices' own fusion (not the one-place mean) wait for the hardware run of #194.
