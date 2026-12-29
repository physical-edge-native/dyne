# GraphCast with its weights kept: how far can its traffic fall?

Written by an AI assistant (Claude Code), 2026-12-29. Status: **plan, written and pushed before the first result.** Changes of
the plan after this commit are listed under "Changes of the plan", with the reason.

## The question

GraphCast (1 degree, 13 levels, published weights) is divided over 4 devices with its weights and its 16 rounds of message
passing kept (`--convert-mode inherit`, see `2026-12-28-conversion-of-public-models.md`). One inference sends 37.9 MB between
the small models and 7.9 MB to and from the global model. Without any training: how much of that can be left out, and what does
it cost in accuracy?

## What is varied

| row | neighbours exchange | global model exchanges | numbers sent as |
|---|---|---|---|
| 1, 2 | every round | every round | 32 bits; 16 bits |
| 3, 4 | every 2nd | every round | 32; 16 |
| 5, 6 | every 4th | every round | 32; 16 |
| 7, 8 | every 2nd | every 2nd | 32; 16 |
| 9, 10 | every 4th | every 4th | 32; 16 |

- **Rounds.** The 16 rounds on the mesh are numbered from 1. "Every Nth" exchanges in rounds 1, 1 + N, 1 + 2N, ...; the first
  round always. 16, 8 or 4 exchanges.
- **In between** the last value received is used: a small model computes its edges with the last values of its neighbours'
  vertices and adds the last correction. The global model goes on computing its edges in every round, with the last summaries;
  its sums are sent in the rounds of an exchange only. A device's own vertices are always up to date.
- **Encoder and decoder** exchange once each (grid values to the mesh; mesh values to the grid). They are never left out and are listed
  separately. The global model has no edges there.
- **16 bits** is IEEE binary16 (1 sign, 5 exponent, 10 fraction bits), rounded to the nearest, ties to even. A value beyond its
  range becomes the largest finite one, +-65504, and is counted; not-a-number stays so. Every number sent is in this format, those of the
  encoder, the decoder and the global model too. Only what is sent is rounded, not a device's own values.
- The exchanges are settings of the conversion, recorded in the plan. They are off by default, and the default gives the same files as before.
- 4 devices that all talk to each other, the same division of the vertices in all rows.

## The data

- ERA5 at 1 degree, 13 levels, every 6 hours, from the public WeatherBench 2 storage
  (`era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr`). The sun's radiation at the top of the atmosphere is not in it and is
  computed with GraphCast's published code. Nothing of the data and no weights are put in the repository.
- **16 forecasts of 6 hours.** The k-th starts at 2016-01-05 00:00 UTC + k x (160 days and 6 hours), k = 0 to 15: from January 2016 to
  August 2022, all after the years the weights were trained on (1979 to 2015). 160 days fall on another part of the year each time, so the
  starts are spread over the seasons, 4 at each of the hours 0, 6, 12 and 18. The number is what about 5 hours of this computer allow.
- **Check before the runs:** the same states are also in the example files published with GraphCast (January 2022), regridded by
  others. For the published one-step example: the difference between the two sources, and the original model's error from each. If the model's
  error is clearly larger from this storage (more than a tenth), that is said beside every figure.

## The measures

Per kind of variable, the 11 that GraphCast predicts (temperature, geopotential, two winds, vertical velocity and humidity, each on
13 levels; temperature at 2 m, pressure at sea level, two winds at 10 m, precipitation of 6 hours):

1. **difference from the original**: against the output of the original model (JAX, all values in 64 bits, one device);
2. **error against ERA5**: against the ERA5 state at the time of the forecast. The original model's own error stands in the same table.

Both are root mean squares over the globe and the 16 forecasts, with the area weights of GraphCast's published loss (its formula for a
grid with poles). Each level is first divided by the published standard deviation of a 6-hour change of that variable at that level
(`diffs_stddev_by_level`), and the 13 levels count equally. So 1 is about the size of an ordinary change in 6 hours. A second table gives the
error in physical units for: geopotential at 500 hPa, temperature at 850, humidity at 700, the winds at 850, vertical velocity at 500, and the
five variables without levels. The spread over the 16 forecasts is given too.

**Baselines**, in both measures:

- *a constant*: the published mean of the variable at the level;
- *the last output repeated*: the original model's forecast made 6 hours earlier, which is for the starting time;
- *the input as output*: the ERA5 state at the starting time.

**Not usable**: a row whose error against ERA5 is, for any of the 11 kinds, not smaller than that of the best baseline. The kinds are named.
Being better than the baselines does not make a row good: the original's error stands beside it, and the ratio to it is given.

## The traffic

Bytes per inference are counted in the real split runs, by the part that receives them, and must equal the plan's figures. Between small models:
encoder, rounds and decoder separately; to and from the global model separately. What stays on a device is not counted.

## Afterwards

The table is reported whatever the figures are. How the kind of the converted model and its four conditions stand with fewer exchanges is said as
well. If the result is poor, this page says whether training would be needed and why; none is done here.

## Limits known beforehand

One model, one division over 4 devices, one step of 6 hours (errors can grow over many steps; not measured), 16 dates, threads of one computer
in place of machines.

## Changes of the plan

- 2026-12-29, 16:10 UTC, after the first five rows were measured: **the error near the interfaces is reported too.** With fewer exchanges the
  averages over the globe change little, but single values differ from the original by far more. Only places near a cut between two devices
  get older values, and an average over the globe dilutes them. So the same two measures are also given by the distance of a grid point from
  the nearest cut, in steps on the finest mesh. This was decided before any such figure was seen. It can only make a row look worse: the
  rule for "not usable" stays as it was, and it is applied to the grid points within one step of a cut as well.
