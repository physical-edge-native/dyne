# GraphCast with its weights kept: how far can its traffic fall?

Written by an AI assistant (Claude Code), 2026-12-29. Status: measured. The plan below ("The question" and what follows) was written
and pushed before the first result; what was changed later is listed at its end.

## Results

"Usable" means here no more than: better than three simple baselines, for every kind of variable.

**The traffic of one inference falls from 45.7 MB to 10.3 MB (23 %) without training, and the forecasts of 6 hours stay usable by the rule
set beforehand.** That is with 16-bit numbers and an exchange between neighbours in every 4th round, the global model exchanging in every round.
It costs accuracy: over all kinds of variable the error against ERA5 grows by 2 %, for geopotential by 12 %, and next to a cut
between two devices by 14 % and 60 %.

- **16-bit numbers cost nothing that can be measured.** They halve the traffic; no error against ERA5 changes by more than 5 parts in a
  million, and no number was out of range. The result is no longer within 1e-4 of the original (largest relative difference 2.3e-3).
- **Fewer exchanges between neighbours** harm the places near a cut only. From 5 steps of the finest mesh on, 73 % of the globe, the error
  grows by at most 0.2 % over all kinds together, and by 2 % for geopotential, the most affected one.
- **Fewer exchanges with the global model** harm the whole globe, above all pressure and geopotential: their errors grow by 55 to
  65 %. It is not worth it: an exchange with both in every 2nd round sends more (12.5 MB) than neighbours in every 4th and the global model
  in every round (10.3 MB), and its error is larger in 10 of the 11 kinds.
- **No row loses to a baseline**, for any of the 11 kinds, over the globe or next to a cut. The closest comes to 67 % of the best baseline's
  error (next to a cut).
- With everything sent, the largest difference from the original over all 16 dates is 1.2e-5: the tolerance of 1e-4 holds on them too.

### The 16 forecasts

The starts, from the record of the runs; each forecast is for 6 hours later.

| start | start | start | start |
|---|---|---|---|
| 2016-01-05 00:00 UTC | 2016-06-13 06:00 UTC | 2016-11-20 12:00 UTC | 2017-04-29 18:00 UTC |
| 2017-10-07 00:00 UTC | 2018-03-16 06:00 UTC | 2018-08-23 12:00 UTC | 2019-01-30 18:00 UTC |
| 2019-07-10 00:00 UTC | 2019-12-17 06:00 UTC | 2020-05-25 12:00 UTC | 2020-11-01 18:00 UTC |
| 2021-04-11 00:00 UTC | 2021-09-18 06:00 UTC | 2022-02-25 12:00 UTC | 2022-08-04 18:00 UTC |

### Traffic

MB (10^6 bytes) per inference between devices, counted in the split runs; every figure equals the plan's.

| neighbours, every … round | global model | bits | encoder | 16 rounds | decoder | to the global model | back | **together** | share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| every | every | 32 | 2.87 | 33.49 | 1.51 | 3.93 | 3.93 | **45.7** | 100 % |
| every | every | 16 | 1.43 | 16.74 | 0.75 | 1.97 | 1.97 | **22.9** | 50 % |
| 2nd | every | 32 | 2.87 | 16.74 | 1.51 | 3.93 | 3.93 | **29.0** | 63 % |
| 2nd | every | 16 | 1.43 | 8.37 | 0.75 | 1.97 | 1.97 | **14.5** | 32 % |
| 4th | every | 32 | 2.87 | 8.37 | 1.51 | 3.93 | 3.93 | **20.6** | 45 % |
| 4th | every | 16 | 1.43 | 4.19 | 0.75 | 1.97 | 1.97 | **10.3** | 23 % |
| 2nd | 2nd | 32 | 2.87 | 16.74 | 1.51 | 1.97 | 1.97 | **25.0** | 55 % |
| 2nd | 2nd | 16 | 1.43 | 8.37 | 0.75 | 0.98 | 0.98 | **12.5** | 27 % |
| 4th | 4th | 32 | 2.87 | 8.37 | 1.51 | 0.98 | 0.98 | **14.7** | 32 % |
| 4th | 4th | 16 | 1.43 | 4.19 | 0.75 | 0.49 | 0.49 | **7.4** | 16 % |

At 10.3 MB the encoder, the decoder and the global model take 6.1 MB, which fewer exchanges between neighbours cannot touch.

### Error against ERA5

Root mean square over the globe and 16 forecasts, in units of an ordinary change in 6 hours.

| neighbours, every … round | global model | bits | wind u 10 m | wind v 10 m | temp. 2 m | geopot. | pressure | humidity | temp. | precip. | wind u | wind v | vert. vel. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **the original** | |  | 0.213 | 0.198 | 0.178 | 0.136 | 0.116 | 0.431 | 0.276 | 0.353 | 0.282 | 0.255 | 0.447 |
| every | every | 32 | 0.213 | 0.198 | 0.178 | 0.136 | 0.116 | 0.431 | 0.276 | 0.353 | 0.282 | 0.255 | 0.447 |
| every | every | 16 | 0.213 | 0.198 | 0.178 | 0.136 | 0.116 | 0.431 | 0.276 | 0.353 | 0.282 | 0.255 | 0.447 |
| 2nd | every | 32 | 0.214 | 0.199 | 0.179 | 0.141 | 0.118 | 0.432 | 0.280 | 0.353 | 0.286 | 0.258 | 0.448 |
| 2nd | every | 16 | 0.214 | 0.199 | 0.179 | 0.141 | 0.118 | 0.432 | 0.280 | 0.353 | 0.286 | 0.258 | 0.448 |
| 4th | every | 32 | 0.216 | 0.202 | 0.180 | 0.153 | 0.126 | 0.435 | 0.286 | 0.355 | 0.294 | 0.266 | 0.450 |
| 4th | every | 16 | 0.216 | 0.202 | 0.180 | 0.153 | 0.126 | 0.435 | 0.286 | 0.355 | 0.294 | 0.266 | 0.450 |
| 2nd | 2nd | 32 | 0.224 | 0.210 | 0.196 | 0.215 | 0.191 | 0.443 | 0.287 | 0.358 | 0.295 | 0.266 | 0.452 |
| 2nd | 2nd | 16 | 0.224 | 0.210 | 0.196 | 0.215 | 0.191 | 0.443 | 0.287 | 0.358 | 0.295 | 0.266 | 0.452 |
| 4th | 4th | 32 | 0.224 | 0.211 | 0.194 | 0.211 | 0.182 | 0.446 | 0.295 | 0.363 | 0.303 | 0.274 | 0.456 |
| 4th | 4th | 16 | 0.224 | 0.211 | 0.194 | 0.211 | 0.182 | 0.446 | 0.295 | 0.363 | 0.303 | 0.274 | 0.456 |
| *a constant* | |  | 2.437 | 1.804 | 6.916 | 16.416 | 4.375 | 4.293 | 8.215 | 1.168 | 3.822 | 2.019 | 0.786 |
| *the last output repeated* | |  | 0.909 | 0.942 | 1.063 | 1.003 | 0.965 | 1.059 | 0.961 | 1.039 | 0.944 | 0.971 | 0.797 |
| *the input as output* | |  | 0.925 | 0.960 | 1.056 | 0.998 | 0.961 | 1.107 | 0.979 | 1.068 | 0.971 | 0.998 | 0.879 |

The same as a ratio to the original model's error. "All together" is the root mean square of the 11 kinds. The last column is over single
forecasts and single kinds: a ratio below 1 means that a forecast happened to be better than the original's.

| neighbours, every … round | global model | bits | wind u 10 m | wind v 10 m | temp. 2 m | geopot. | pressure | humidity | temp. | precip. | wind u | wind v | vert. vel. | all together | per date, any kind: least to most |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| every | every | 32 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 to 1.00 |
| every | every | 16 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 to 1.00 |
| 2nd | every | 32 | 1.003 | 1.003 | 1.003 | 1.032 | 1.015 | 1.004 | 1.013 | 1.002 | 1.012 | 1.014 | 1.004 | 1.007 | 0.97 to 1.07 |
| 2nd | every | 16 | 1.003 | 1.003 | 1.003 | 1.032 | 1.015 | 1.004 | 1.013 | 1.002 | 1.012 | 1.014 | 1.004 | 1.007 | 0.97 to 1.07 |
| 4th | every | 32 | 1.015 | 1.020 | 1.007 | 1.121 | 1.081 | 1.011 | 1.037 | 1.006 | 1.041 | 1.046 | 1.008 | 1.021 | 0.97 to 1.21 |
| 4th | every | 16 | 1.015 | 1.020 | 1.007 | 1.121 | 1.081 | 1.011 | 1.037 | 1.006 | 1.041 | 1.046 | 1.008 | 1.021 | 0.97 to 1.21 |
| 2nd | 2nd | 32 | 1.053 | 1.063 | 1.097 | 1.576 | 1.646 | 1.029 | 1.041 | 1.014 | 1.044 | 1.045 | 1.013 | 1.059 | 0.97 to 2.10 |
| 2nd | 2nd | 16 | 1.053 | 1.063 | 1.097 | 1.576 | 1.646 | 1.029 | 1.041 | 1.014 | 1.044 | 1.045 | 1.013 | 1.059 | 0.97 to 2.10 |
| 4th | 4th | 32 | 1.054 | 1.067 | 1.088 | 1.549 | 1.566 | 1.037 | 1.068 | 1.029 | 1.074 | 1.077 | 1.022 | 1.069 | 0.98 to 2.13 |
| 4th | 4th | 16 | 1.054 | 1.067 | 1.088 | 1.549 | 1.566 | 1.037 | 1.068 | 1.029 | 1.074 | 1.077 | 1.022 | 1.069 | 0.98 to 2.13 |

### Difference from the original model's output

| neighbours, every … round | global model | bits | wind u 10 m | wind v 10 m | temp. 2 m | geopot. | pressure | humidity | temp. | precip. | wind u | wind v | vert. vel. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| every | every | 32 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| every | every | 16 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2nd | every | 32 | 0.017 | 0.017 | 0.012 | 0.037 | 0.024 | 0.037 | 0.047 | 0.027 | 0.043 | 0.045 | 0.044 |
| 2nd | every | 16 | 0.017 | 0.017 | 0.012 | 0.037 | 0.024 | 0.037 | 0.047 | 0.027 | 0.043 | 0.045 | 0.044 |
| 4th | every | 32 | 0.038 | 0.040 | 0.020 | 0.070 | 0.053 | 0.062 | 0.075 | 0.049 | 0.081 | 0.080 | 0.062 |
| 4th | every | 16 | 0.038 | 0.040 | 0.020 | 0.070 | 0.053 | 0.062 | 0.075 | 0.049 | 0.081 | 0.080 | 0.062 |
| 2nd | 2nd | 32 | 0.073 | 0.072 | 0.082 | 0.166 | 0.150 | 0.096 | 0.082 | 0.075 | 0.086 | 0.080 | 0.089 |
| 2nd | 2nd | 16 | 0.073 | 0.072 | 0.082 | 0.166 | 0.150 | 0.096 | 0.082 | 0.075 | 0.086 | 0.080 | 0.089 |
| 4th | 4th | 32 | 0.073 | 0.073 | 0.078 | 0.165 | 0.142 | 0.110 | 0.102 | 0.096 | 0.111 | 0.104 | 0.106 |
| 4th | 4th | 16 | 0.073 | 0.073 | 0.078 | 0.165 | 0.142 | 0.110 | 0.102 | 0.096 | 0.111 | 0.104 | 0.106 |
| *a constant* | |  | 2.416 | 1.790 | 6.912 | 16.421 | 4.381 | 4.247 | 8.211 | 1.131 | 3.806 | 1.998 | 0.698 |
| *the last output repeated* | |  | 0.879 | 0.915 | 1.051 | 0.993 | 0.959 | 0.935 | 0.915 | 0.982 | 0.894 | 0.933 | 0.682 |
| *the input as output* | |  | 0.900 | 0.936 | 1.045 | 0.989 | 0.957 | 1.000 | 0.938 | 1.014 | 0.926 | 0.964 | 0.790 |

### Near the cuts

The error against ERA5 as a ratio to the original's at the same places, by the distance of a grid point's mesh vertex from the nearest vertex of
another device (1: it has a neighbour on another device). The rows with everything sent are left out (over the globe they equal the original to all
digits shown). Where only the neighbours exchange less, the figures are from one of the two number formats (every 2nd round: 32 bits; every
4th: 16 bits); over the globe the two agree in all digits shown.

| distance from the nearest cut | share of the area | neighbours, every … round | global model | all kinds together | the most affected kind |
|---|---:|---|---|---:|---|
| within 1 step | 7 % | 2nd | every | 1.048 | geopot.: 1.17 |
|  |  | 4th | every | 1.143 | geopot.: 1.60 |
|  |  | 2nd | 2nd | 1.091 | geopot.: 1.57 |
|  |  | 4th | 4th | 1.182 | geopot.: 1.88 |
| 2 to 4 | 20 % | 2nd | every | 1.010 | geopot.: 1.07 |
|  |  | 4th | every | 1.032 | geopot.: 1.24 |
|  |  | 2nd | 2nd | 1.049 | pressure: 1.53 |
|  |  | 4th | 4th | 1.071 | geopot.: 1.64 |
| 5 and more | 73 % | 2nd | every | 1.000 | geopot.: 1.01 |
|  |  | 4th | every | 1.002 | geopot.: 1.02 |
|  |  | 2nd | 2nd | 1.058 | pressure: 1.70 |
|  |  | 4th | 4th | 1.053 | pressure: 1.55 |

Single grid points can be worse still: over all kinds together up to 2.7 times the original's error. The error is more than 1.5 times the original's
on 0.8 % of the globe at most.

### In physical units

Error against ERA5:

| neighbours, every … round | global model | bits | geopot. 500 (m2/s2) | temp. 850 (K) | humidity 700 (g/kg) | wind u 850 (m/s) | wind v 850 (m/s) | vert. vel. 500 (Pa/s) | temp. 2 m (K) | pressure (Pa) | wind v 10 m (m/s) | wind u 10 m (m/s) | precip. (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **the original** | |  | 23.7 | 0.38 | 0.303 | 0.729 | 0.736 | 0.103 | 0.465 | 31 | 0.491 | 0.479 | 0.67 |
| every | every | 32 | 23.7 | 0.38 | 0.303 | 0.729 | 0.736 | 0.103 | 0.465 | 31 | 0.491 | 0.479 | 0.67 |
| every | every | 16 | 23.7 | 0.38 | 0.303 | 0.729 | 0.736 | 0.103 | 0.465 | 31 | 0.491 | 0.479 | 0.67 |
| 2nd | every | 32 | 24.3 | 0.381 | 0.304 | 0.731 | 0.739 | 0.103 | 0.467 | 31.5 | 0.492 | 0.48 | 0.671 |
| 2nd | every | 16 | 24.3 | 0.381 | 0.304 | 0.731 | 0.739 | 0.103 | 0.467 | 31.5 | 0.492 | 0.48 | 0.671 |
| 4th | every | 32 | 26.3 | 0.383 | 0.305 | 0.738 | 0.748 | 0.104 | 0.468 | 33.5 | 0.5 | 0.486 | 0.675 |
| 4th | every | 16 | 26.3 | 0.383 | 0.305 | 0.738 | 0.748 | 0.104 | 0.468 | 33.5 | 0.5 | 0.486 | 0.675 |
| 2nd | 2nd | 32 | 42.4 | 0.396 | 0.311 | 0.765 | 0.773 | 0.104 | 0.51 | 51.1 | 0.521 | 0.504 | 0.68 |
| 2nd | 2nd | 16 | 42.4 | 0.396 | 0.311 | 0.765 | 0.773 | 0.104 | 0.51 | 51.1 | 0.521 | 0.504 | 0.68 |
| 4th | 4th | 32 | 41.6 | 0.4 | 0.313 | 0.761 | 0.774 | 0.105 | 0.506 | 48.6 | 0.523 | 0.504 | 0.69 |
| 4th | 4th | 16 | 41.6 | 0.4 | 0.313 | 0.761 | 0.774 | 0.105 | 0.506 | 48.6 | 0.523 | 0.504 | 0.69 |
| *a constant* | |  | 3175 | 14.2 | 2.95 | 8.21 | 5.77 | 0.192 | 18 | 1167 | 4.47 | 5.48 | 2.22 |
| *the last output repeated* | |  | 235 | 1.5 | 0.926 | 2.8 | 3.22 | 0.202 | 2.77 | 258 | 2.34 | 2.04 | 1.97 |
| *the input as output* | |  | 234 | 1.53 | 0.95 | 2.86 | 3.29 | 0.222 | 2.75 | 257 | 2.38 | 2.08 | 2.03 |

Difference from the original:

| neighbours, every … round | global model | bits | geopot. 500 (m2/s2) | temp. 850 (K) | humidity 700 (g/kg) | wind u 850 (m/s) | wind v 850 (m/s) | vert. vel. 500 (Pa/s) | temp. 2 m (K) | pressure (Pa) | wind v 10 m (m/s) | wind u 10 m (m/s) | precip. (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| every | every | 32 | 4.5e-05 | 4.29e-07 | 2.9e-07 | 8.37e-07 | 8.46e-07 | 8.23e-08 | 4.02e-07 | 5.28e-05 | 5.9e-07 | 5.68e-07 | 6.09e-07 |
| every | every | 16 | 0.00621 | 3.7e-05 | 2.2e-05 | 7.89e-05 | 7.67e-05 | 7.57e-06 | 3.41e-05 | 0.00745 | 5.92e-05 | 5.65e-05 | 5.13e-05 |
| 2nd | every | 32 | 5.38 | 0.0291 | 0.0168 | 0.0549 | 0.0615 | 0.00702 | 0.0322 | 6.45 | 0.0425 | 0.0381 | 0.0521 |
| 2nd | every | 16 | 5.38 | 0.0291 | 0.0168 | 0.0549 | 0.0615 | 0.00702 | 0.0322 | 6.45 | 0.0425 | 0.0381 | 0.0521 |
| 4th | every | 32 | 11.7 | 0.0515 | 0.0305 | 0.119 | 0.136 | 0.0123 | 0.0534 | 14 | 0.0991 | 0.0844 | 0.094 |
| 4th | every | 16 | 11.7 | 0.0515 | 0.0305 | 0.119 | 0.136 | 0.0123 | 0.0534 | 14 | 0.0991 | 0.0844 | 0.094 |
| 2nd | 2nd | 32 | 34.2 | 0.117 | 0.067 | 0.234 | 0.248 | 0.0217 | 0.214 | 39.9 | 0.179 | 0.165 | 0.143 |
| 2nd | 2nd | 16 | 34.2 | 0.117 | 0.067 | 0.234 | 0.248 | 0.0217 | 0.214 | 39.9 | 0.179 | 0.165 | 0.143 |
| 4th | 4th | 32 | 33.8 | 0.128 | 0.0737 | 0.23 | 0.249 | 0.0264 | 0.203 | 38 | 0.181 | 0.164 | 0.182 |
| 4th | 4th | 16 | 33.8 | 0.128 | 0.0737 | 0.23 | 0.249 | 0.0264 | 0.203 | 38 | 0.181 | 0.164 | 0.182 |
| *a constant* | |  | 3174 | 14.2 | 2.93 | 8.16 | 5.73 | 0.169 | 18 | 1169 | 4.44 | 5.43 | 2.15 |
| *the last output repeated* | |  | 234 | 1.45 | 0.861 | 2.7 | 3.12 | 0.176 | 2.74 | 256 | 2.27 | 1.98 | 1.87 |
| *the input as output* | |  | 233 | 1.48 | 0.891 | 2.77 | 3.2 | 0.2 | 2.73 | 255 | 2.32 | 2.02 | 1.93 |

### The kind of the converted model

All ten are of the kind `structure_native`, with all four conditions met, and `dyne verify` accepts them. The conditions say who
exchanges with whom and what: small models with their neighbours only, and summaries and corrections with the global model. They
do not say how often, so fewer exchanges do not touch them. What changes is the promise: with everything sent the plan says that
the result agrees with the original within 1e-4; with less it says that the result is an approximation and records a measured value
(`task_metric`), with the settings under `round_exchange`.

### Would training be needed?

Not for a model that is usable by the rule above at 10.3 MB. Two things would need more than settings: the error near the cuts, which the
weights were not trained for, since they never saw a neighbour's older values; and the 6.1 MB of encoder, decoder and global model.
Whether training would mend the first was not tried.

### Check of the data

For the published one-step example (January 2022) the original model's error from the WeatherBench 2 states, against the states of the same
storage, is lower than from the published file for all 11 kinds (for example 0.250 against 0.284 for the wind u at 10 m, and 0.468 against 0.613 for the
vertical velocity). These states are averages over cells and so smoother. The condition of the plan for a remark beside every figure, an error more than a tenth larger, is not met.

### What this does not show

- **One step of 6 hours.** GraphCast is used by feeding its output back. Errors near a cut grow and spread over many steps: see `2026-12-29-graphcast-ten-days.md`.
- 16 dates, 4 devices, one division. With more devices more of the globe is near a cut, so fewer exchanges would harm more.
- The rows with a reduced exchange with the global model also reduce the one between neighbours; the global model's part is read off by
  comparing rows. Why pressure is a little worse with every 2nd round than with every 4th was not looked into.
- Time was not measured. The devices were threads of one computer.

### How it was run

```text
dyne partition graphcast/model.onnx --devices 4 --ai-mode structure-native --representatives 162 --places-file graphcast/places.txt \
    --exchange-every 4 --global-exchange-every 1 --exchange-format f16 --data two-samples.npy -o out/
dyne verify out/
dyne run out/ --inputs work/inputs --outputs work/outputs/4th-every-16
```

The inputs, the original's outputs and the tables: `python -m dyne_export.graphcast_accuracy` (`inputs`, `score`, `tables`). It needs GraphCast's published
code and checkpoint; its description says what else. It was written after this page from the scripts the page was made with, and
gives the same figures for the row "every 2nd round, 32 bits", the baselines and the places near the cuts.

ERA5: Copernicus Climate Change Service, Hersbach et al. (2020), as prepared by WeatherBench 2 (Rasp et al., 2024). The figures here are derived
from it; the data are not passed on. The weights of GraphCast are for non-commercial use and are not passed on either.

# The plan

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
- For the measure that the plan file records, the conversion needs data: the first two of the 16 dates were used.
