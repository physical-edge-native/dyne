# GraphCast with less traffic: forecasts of 10 days

Written by an AI assistant (Claude Code), 2026-12-29. Status: the original and the row "less traffic" are measured; the check row was
stopped after a few steps to save cost and has no result. The plan below ("The question" and what follows) was written and pushed before the first result.

## Results

**The errors at the cuts do spread, and they do not run away.** With 10.3 MB for one inference instead of 45.7 MB, a forecast's error against ERA5, all
kinds of variable together, is 2 % above the original's after 6 hours, 4 % after 1 day, 12 % after 3 days, at most 14 % (after about 4 days), and
3 % after 10 days, when the original itself is hardly better than the usual weather.

- **What it costs in days:** after 3 days the forecast with less traffic is as wrong as the original is 16 hours later; after 5 days, 21 hours later.
  For geopotential, the worst kind, it is about a day from the third day to the fifth.
- **Geopotential** suffers most: up to 40 % more error over the globe (after 2 days) and twice the error next to a cut. Pressure and temperature
  follow with up to about 20 %, the winds aloft with up to 15 %. Vertical velocity and precipitation hardly change (at most 5 % in the table).
- **By the rule set beforehand it is not usable from 6 days and 6 hours on**: from there on it no longer beats the usual weather for precipitation,
  which the original does until 6 days and 18 hours. For the wind u at 10 m that point comes after 8.5 days instead of 9; for
  temperature and the wind u aloft after 9.75 days, and for the original not within 10. For the other seven kinds it loses no earlier than the original.
  Before that point it beats every baseline for every kind.
- All three starts show the same: 11 to 15 % after 5 days.

### Error against ERA5

The original / less traffic, over the globe and the 3 starts, in units of an ordinary change in 6 hours.

| kind | 6 h | 1 day | 2 days | 3 days | 5 days | 7 days | 10 days |
|---|---:|---:|---:|---:|---:|---:|---:|
| wind u 10 m | 0.17 / 0.18 | 0.35 / 0.37 | 0.51 / 0.54 | 0.71 / 0.75 | 1.03 / 1.12 | 1.41 / 1.44 | 1.99 / 2.04 |
| wind v 10 m | 0.16 / 0.16 | 0.33 / 0.34 | 0.48 / 0.50 | 0.63 / 0.68 | 0.94 / 1.02 | 1.33 / 1.33 | 1.93 / 1.89 |
| temp. 2 m | 0.18 / 0.18 | 0.24 / 0.25 | 0.30 / 0.31 | 0.35 / 0.38 | 0.50 / 0.57 | 0.68 / 0.73 | 1.02 / 1.00 |
| geopot. | 0.12 / 0.13 | 0.27 / 0.34 | 0.47 / 0.65 | 0.69 / 0.95 | 1.24 / 1.61 | 2.08 / 2.29 | 3.60 / 3.82 |
| pressure | 0.09 / 0.11 | 0.21 / 0.24 | 0.36 / 0.43 | 0.57 / 0.66 | 1.04 / 1.20 | 1.75 / 1.69 | 2.99 / 3.00 |
| humidity | 0.39 / 0.39 | 0.78 / 0.79 | 0.97 / 1.02 | 1.12 / 1.20 | 1.40 / 1.49 | 1.65 / 1.77 | 2.06 / 2.11 |
| temp. | 0.24 / 0.25 | 0.46 / 0.51 | 0.62 / 0.72 | 0.79 / 0.94 | 1.14 / 1.35 | 1.59 / 1.74 | 2.30 / 2.45 |
| precip. | 0.41 / 0.41 | 0.75 / 0.76 | 0.87 / 0.89 | 0.92 / 0.97 | 1.15 / 1.18 | 1.25 / 1.27 | 1.35 / 1.35 |
| wind u | 0.24 / 0.25 | 0.48 / 0.51 | 0.65 / 0.71 | 0.82 / 0.92 | 1.17 / 1.35 | 1.62 / 1.76 | 2.34 / 2.45 |
| wind v | 0.21 / 0.23 | 0.42 / 0.45 | 0.56 / 0.61 | 0.70 / 0.76 | 0.99 / 1.12 | 1.40 / 1.47 | 2.11 / 2.07 |
| vert. vel. | 0.42 / 0.42 | 0.57 / 0.57 | 0.61 / 0.62 | 0.64 / 0.65 | 0.71 / 0.73 | 0.79 / 0.79 | 0.85 / 0.84 |

The baselines at three lead times:

| kind | the start: 1 day | 5 days | 10 days | the usual weather: 1 day | 5 days | 10 days | a constant: 1 day | 5 days | 10 days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wind u 10 m | 1.75 | 2.47 | 2.39 | 1.76 | 1.78 | 1.75 | 2.49 | 2.47 | 2.39 |
| wind v 10 m | 1.95 | 2.31 | 2.12 | 1.61 | 1.66 | 1.53 | 1.83 | 1.90 | 1.75 |
| temp. 2 m | 0.76 | 1.16 | 1.30 | 1.05 | 0.93 | 0.99 | 6.78 | 6.75 | 6.77 |
| geopot. | 2.61 | 5.14 | 5.11 | 3.93 | 3.93 | 4.03 | 16.77 | 16.72 | 17.02 |
| pressure | 2.25 | 3.78 | 3.61 | 2.59 | 2.68 | 2.72 | 4.38 | 4.29 | 4.29 |
| humidity | 1.95 | 2.69 | 2.64 | 2.17 | 2.22 | 2.17 | 4.39 | 4.41 | 4.29 |
| temp. | 2.03 | 3.15 | 3.18 | 2.35 | 2.36 | 2.39 | 8.28 | 8.28 | 8.35 |
| precip. | 1.56 | 1.73 | 1.62 | 1.25 | 1.29 | 1.17 | 1.32 | 1.36 | 1.22 |
| wind u | 1.96 | 3.22 | 3.22 | 2.35 | 2.42 | 2.38 | 3.79 | 3.81 | 3.86 |
| wind v | 2.07 | 2.79 | 2.56 | 1.92 | 2.00 | 1.89 | 1.97 | 2.13 | 1.96 |
| vert. vel. | 1.00 | 1.04 | 1.01 | 0.76 | 0.76 | 0.72 | 0.81 | 0.81 | 0.77 |

### As a ratio to the original's error

| lead time | wind u 10 m | wind v 10 m | temp. 2 m | geopot. | pressure | humidity | temp. | precip. | wind u | wind v | vert. vel. | **all together** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 h | 1.02 | 1.03 | 1.01 | 1.13 | 1.13 | 1.01 | 1.04 | 1.00 | 1.05 | 1.06 | 1.01 | 1.02 |
| 1 day | 1.03 | 1.03 | 1.02 | 1.26 | 1.11 | 1.02 | 1.10 | 1.01 | 1.07 | 1.06 | 1.01 | 1.04 |
| 2 days | 1.05 | 1.05 | 1.04 | 1.38 | 1.20 | 1.05 | 1.16 | 1.03 | 1.10 | 1.09 | 1.02 | 1.09 |
| 3 days | 1.06 | 1.07 | 1.07 | 1.38 | 1.16 | 1.08 | 1.19 | 1.05 | 1.13 | 1.10 | 1.02 | 1.12 |
| 5 days | 1.09 | 1.09 | 1.13 | 1.30 | 1.15 | 1.07 | 1.18 | 1.03 | 1.15 | 1.12 | 1.02 | 1.13 |
| 7 days | 1.02 | 1.00 | 1.07 | 1.10 | 0.97 | 1.07 | 1.10 | 1.02 | 1.08 | 1.05 | 1.01 | 1.05 |
| 10 days | 1.02 | 0.98 | 0.98 | 1.06 | 1.00 | 1.03 | 1.07 | 1.00 | 1.05 | 0.98 | 0.99 | 1.03 |

A ratio below 1 late in the forecast is chance: by then the two forecasts have drifted apart, and either can be the luckier one.

### By distance from the nearest cut

Bands as on the first page: 7 %, 20 % and 73 % of the globe.

| distance from the nearest cut | 6 h | 1 day | 2 days | 3 days | 5 days | 7 days | 10 days |
|---|---:|---:|---:|---:|---:|---:|---:|
| all together, the whole globe | 1.02 | 1.04 | 1.09 | 1.12 | 1.13 | 1.05 | 1.03 |
| all together, within 1 step | 1.13 | 1.11 | 1.18 | 1.22 | 1.15 | 1.11 | 1.03 |
| all together, 2 to 4 | 1.03 | 1.07 | 1.12 | 1.17 | 1.13 | 1.07 | 1.05 |
| all together, 5 and more | 1.00 | 1.02 | 1.06 | 1.09 | 1.13 | 1.04 | 1.02 |
| geopotential, the whole globe | 1.13 | 1.26 | 1.38 | 1.38 | 1.30 | 1.10 | 1.06 |
| geopotential, within 1 step | 1.62 | 1.89 | 2.00 | 1.84 | 1.41 | 1.22 | 1.06 |
| geopotential, 2 to 4 | 1.23 | 1.53 | 1.65 | 1.68 | 1.37 | 1.16 | 1.11 |
| geopotential, 5 and more | 1.04 | 1.12 | 1.27 | 1.28 | 1.27 | 1.08 | 1.05 |
| temperature, the whole globe | 1.04 | 1.10 | 1.16 | 1.19 | 1.18 | 1.10 | 1.07 |
| temperature, within 1 step | 1.28 | 1.39 | 1.48 | 1.45 | 1.31 | 1.21 | 1.12 |
| temperature, 2 to 4 | 1.08 | 1.21 | 1.34 | 1.36 | 1.24 | 1.15 | 1.13 |
| temperature, 5 and more | 1.00 | 1.03 | 1.08 | 1.12 | 1.16 | 1.08 | 1.05 |

At first the harm is at the cuts alone; after 5 days it is nearly the same everywhere.

### How long each beats every baseline

The first lead time, in days, at which a baseline is as good or better:

| row | wind u 10 m | wind v 10 m | temp. 2 m | geopot. | pressure | humidity | temp. | precip. | wind u | wind v | vert. vel. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the original | 9 | 8 | 9.75 | not in 10 | 9 | not in 10 | not in 10 | 6.75 | not in 10 | 9 | 6.25 |
| less traffic | 8.5 | 8 | 10 | not in 10 | 9.25 | not in 10 | 9.75 | 6.25 | 9.75 | 9 | 6.25 |

### Each start

Ratio to the original's error, all kinds together:

| start | 6 h | 1 day | 2 days | 3 days | 5 days | 7 days | 10 days |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2020-01-15 | 1.02 | 1.03 | 1.07 | 1.12 | 1.13 | 1.05 | 1.08 |
| 2020-05-16 | 1.02 | 1.05 | 1.08 | 1.11 | 1.11 | 1.03 | 0.98 |
| 2020-09-15 | 1.03 | 1.05 | 1.10 | 1.13 | 1.15 | 1.08 | 1.04 |

### What was expected, and what came out

1. *The harm spreads until it is about the same everywhere after 3 to 5 days*: yes, after 5 days (1.15, 1.13 and 1.13 in the three bands; after 3 days still 1.22, 1.17 and 1.09).
2. *The ratio grows to between 1.05 and 1.2 and then falls back towards 1*: yes, to 1.14 after 4 days and 6 hours, and 1.03 after 10 days.
3. *Geopotential and pressure stay the worst*: half. Geopotential does; from the third day on temperature is worse affected than pressure.
4. *The forecast does not run away*: it did not, in 40 steps.
5. *The check stays within 1 %*: not measured.

### What this does not show

- **Three starts are few.** The rise to 11 to 15 % is the same in all three; differences of a few per cent between kinds, and everything after about 7 days, are not certain.
- 4 devices and one division. With more devices more of the globe is near a cut.
- 10 days. Nothing is said of longer runs.
- Extreme weather, storms in particular, was not looked at; an average over the globe does not show how a single storm fares near a cut.
- How the rows between (16 bits with every round exchanged: 22.9 MB; every 2nd round: 14.5 MB) do over 10 days: neither was measured.

### Checks of the scripts

Three steps from 2020-05-16 agree with the published code's own loop: the largest difference is 3e-5 of a 6-hour change (32 bits there, 64 bits
here). The scripts reproduce the table of the first page. The original's error for geopotential at 500 hPa after 5 days is 27 m in height.

### How it was run

`python -m dyne_export.graphcast_accuracy forecast … --first 2020-01-15T00 --every 2928 --count 3 --steps 40 --row original --row less=out/`, then `leads`;
`out/` is the conversion with `--exchange-every 4 --exchange-format f16`. One step of the three forecasts took 2.5 minutes for the original and 4 for the
divided model, on 4 cores.

ERA5: Copernicus Climate Change Service, Hersbach et al. (2020), as prepared by WeatherBench 2 (Rasp et al., 2024). Neither the data nor the weights are passed on.

# The plan

## The question

Divided over 4 devices with its weights kept, GraphCast can send 10.3 MB for one inference instead of 45.7 MB; one step of 6 hours is then
2 % worse over the globe and 14 % worse next to a cut between two devices (`2026-12-29-graphcast-exchange-and-accuracy.md`). GraphCast is
used by feeding its output back. Do the errors at the cuts grow and spread over 10 days?

## What is run

40 steps of 6 hours from each of three starts, 2020-01-15, 2020-05-16 and 2020-09-15, at 0 UTC (122 days apart): winter, spring and autumn of
the northern half. All are after the years the weights were trained on. **Three starts are few**: they can show a strong effect, and not
a small one; figures are given for each start too.

| row | how |
|---|---|
| the original | one device, all values in 64 bits (JAX) |
| **less traffic** (10.3 MB) | neighbours exchange in every 4th round, the global model in every round, numbers sent in 16 bits |
| *a check* (22.9 MB), if time allows | everything exchanged in every round, numbers sent in 16 bits |

The check shows how fast two forecasts drift apart that differ by rounding alone: the weather is chaotic, and a small difference grows by itself.

- **Feeding back.** The forecast's own states are the input of the next step: the newest one and the one 6 hours before it. The first step has
  two ERA5 states. Every variable is fed back as it was forecast, precipitation too, without correction, in 32 bits.
- **Forcings.** The sun's radiation at the top of the atmosphere and the time of day and year are computed for the time of each step by GraphCast's published
  code. They are not forecast and use nothing from ERA5. The height of the ground and the share of land are fixed.
- Before the runs, three steps are compared with the published code's own loop (`rollout`), and the scripts reproduce the table of the first page.

## The measures

As on the first page: root mean squares with the area weights of GraphCast's loss, in units of an ordinary 6-hour change, for the 11 kinds of variable, at every
step; shown for 6 hours and for 1, 2, 3, 5, 7 and 10 days. Against ERA5 at that time, as a ratio to the original's error, and against the original's own
forecast. Over the globe, and by distance from the nearest cut (within 1 step of the finest mesh, 2 to 4, 5 and more).

**Baselines** at every lead time:

- *the start*: the ERA5 state at the start, kept for 10 days;
- *a constant*: the published mean of the variable at the level;
- *the usual weather*: ERA5's mean of 1990 to 2019 for that day of the year and hour (WeatherBench 2 has it at 1.5 degrees; brought to 1 degree by linear
  interpolation). After some days this is the one that counts: a forecast that does not beat it says nothing about the weather of that day.

For every kind the first lead time is given at which a baseline is as good or better, for each row and for the original. **The rule:** "less traffic" is
called not usable from the lead time on at which it loses to a baseline for a kind where the original does not yet.

## What I expect

1. The harm next to the cuts spreads: after 3 to 5 days the ratio to the original's error is about the same everywhere.
2. The ratio over the globe grows from 1.02 to between 1.05 and 1.2 in the first days, and then falls back towards 1, because the original's own error
   grows until both are as wrong as two unrelated states.
3. Geopotential and pressure stay the worst affected.
4. The forecast stays finite and does not run away. If it did, the ratio would keep growing; that is the danger this test looks for.
5. The check stays within 1 % of the original's error for all 10 days.

## Changes of the plan

- The check row was dropped (2026-12-29); the plan had it "if time allows".
