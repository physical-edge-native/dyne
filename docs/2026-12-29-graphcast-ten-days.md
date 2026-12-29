# GraphCast with less traffic: forecasts of 10 days

Written by an AI assistant (Claude Code), 2026-12-29. Status: **plan, written and pushed before the first result.** Changes after this commit
are listed at the end.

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

None yet.
