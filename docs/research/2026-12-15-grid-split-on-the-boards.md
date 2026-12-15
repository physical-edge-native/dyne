# The grid split choice with the boards' figures (issue #359)

*Research notes, 2026-12-15. Written by an AI assistant (Claude Code, dyne's session). Continues
`docs/research/2026-12-14-partitioner-comparison.md` (#355, #357). The numbers below come from `dyne_split::evaluate` run
with the figures given in each row. Web sources were read on 2026-12-15 and are listed at the end; most are forum
reports, marked as such.*

## Question

The comparison of #355 used placeholder figures: 10^7 operations per second and 1 ms per message. On those, rectangles send
the fewest bytes, but strips often give a shorter step, because every extra neighbour costs one message latency.
`best_grid_split` (#357) chooses by that model. What do the boards' own figures say, and what should the hardware day
(#340) measure to settle it?

## The boards' figures dyne already has

| figure | value | source |
|---|---|---|
| border round trip, 2 boards, 2026-08 | median 6.5 ms, 95th percentile 18 ms, maximum about 95 ms; no loss in 2000 exchanges | `docs/2026-08-16-m2-report.md` |
| border round trip, 2026-11-17 | about 4 ms | `docs/STATUS.md` (PR #283's note) |
| wait per step, 2026-11-17 | median 17–20 ms | same |
| compute, heat on a 41×41 block | about 67 µs per point per step, mostly the interpreter and PSRAM rather than arithmetic | `docs/STATUS.md` (PR #284's note), an estimate not yet measured directly |

67 µs per point is about 1.5 × 10^5 operations per second at the cost model's 10 operations per point. That is about 70
times slower than the placeholder. Half a round trip gives the latency per message: about 2 ms from the November run,
9 ms from the August 95th percentile.

## Rectangles against strips with these figures

Rectangles are the factorisation `best_rectangles` picks for equal devices; strips are rows (rectangles 1×N). The last
column is the busiest device's compute as a share of the faster split's step.

| speed (ops/s) | latency (ms) | grid | devices | rectangles | step (ms) | strips | step (ms) | compute share of the faster |
|---|---:|---|---:|---|---:|---|---:|---:|
| 1.0e7 | 1 | 41x41 | 4 | 2x2 | 2.78 | 1x4 | 3.07 | 16% |
| 1.0e7 | 1 | 41x41 | 6 | 2x3 | 3.74 | 1x6 | 2.94 | 10% |
| 1.0e7 | 1 | 41x41 | 9 | 3x3 | 4.64 | 1x9 | 2.86 | 7% |
| 1.0e7 | 1 | 161x161 | 4 | 2x2 | 9.86 | 1x4 | 11.02 | 67% |
| 1.0e7 | 1 | 161x161 | 6 | 2x3 | 9.10 | 1x6 | 8.92 | 49% |
| 1.0e7 | 1 | 161x161 | 9 | 3x3 | 8.64 | 1x9 | 7.47 | 39% |
| 1.5e5 | 2 | 41x41 | 4 | 2x2 | 33.74 | 1x4 | 32.39 | 93% |
| 1.5e5 | 2 | 41x41 | 6 | 2x3 | 26.05 | 1x6 | 23.79 | 80% |
| 1.5e5 | 2 | 41x41 | 9 | 3x3 | 21.51 | 1x9 | 18.32 | 75% |
| 1.5e5 | 2 | 161x161 | 4 | 2x2 | 442.70 | 1x4 | 443.35 | 99% |
| 1.5e5 | 2 | 161x161 | 6 | 2x3 | 299.33 | 1x6 | 296.38 | 98% |
| 1.5e5 | 2 | 161x161 | 9 | 3x3 | 204.13 | 1x9 | 199.78 | 97% |
| 1.5e5 | 9 | 41x41 | 4 | 2x2 | 47.74 | 1x4 | 45.99 | 65% |
| 1.5e5 | 9 | 41x41 | 6 | 2x3 | 47.05 | 1x6 | 37.79 | 51% |
| 1.5e5 | 9 | 41x41 | 9 | 3x3 | 49.51 | 1x9 | 32.32 | 42% |
| 1.5e5 | 9 | 161x161 | 4 | 2x2 | 456.70 | 1x4 | 450.35 | 98% |
| 1.5e5 | 9 | 161x161 | 6 | 2x3 | 320.33 | 1x6 | 310.38 | 93% |
| 1.5e5 | 9 | 161x161 | 9 | 3x3 | 232.13 | 1x9 | 213.78 | 90% |

The first block is the placeholder of #355; the other two use the boards' figures.

## What this suggests

1. **On the boards, compute dominates the step, so the split's shape changes the step by little.**
   - At the November latency (2 ms per message), compute is 75–99% of the faster step.
   - Strips are faster in every case but one, by 4–15% on 41×41 and at most 2.1% on 161×161. The exception is
     4 devices on 161×161, where rectangles are 0.15% faster.
   - What decides is the balance (the largest block) and the busiest device's neighbour count, not the bytes.
2. **When messages are slow, strips win more.**
   - At 9 ms per message (the August 95th percentile), strips are 35% faster at 9 devices on 41×41: 32.3 ms against
     49.5 ms.
   - Small blocks on many devices are where the neighbour count matters.
3. **`best_grid_split` picks the faster shape in every row by construction.** It is only as good as the model, and
   whether the model is right is the open question below.

## Where the model may be wrong

- **One message after another.** `evaluate` adds up the latency of every incoming link, as if one radio took the
  messages strictly one after another.
  - In `node-esp32` the boards send UDP through an access point. Each message between two boards is then sent twice
    over the air (to the access point, then from it), and all boards share one channel and wait for it (CSMA/CA) [aruba]
    [ieee]. So airtime does add up per message, as modelled.
  - A message of a few hundred bytes takes well under 1 ms of airtime at Wi-Fi rates. Most of the measured 2–3 ms per
    message is waiting in the stacks and for the channel, and part of that waiting can overlap between neighbours.
  - The model may therefore overcharge the extra neighbours of rectangles. Only a measurement can say by how much.
- **Waiting for the slowest neighbour.** The November run waited 17–20 ms per step against a 4 ms round trip. Most of
  the wait is the neighbours finishing their own compute at different times (lockstep), not the link. `evaluate` models
  one step of the slowest device, not this drift. It favours balance, as point 1 does, but it does not predict the wait.
- **ESP-NOW (#70) would change the figures, not the question.**
  - Forum measurements put one ESP-NOW message of 127–250 bytes at about 1.5–2 ms of airtime at the default 1 Mbit/s,
    and a round trip of about 3–6 ms; higher rates shorten it [hackaday] [esp32forum]. Broadcast is reported to skip
    acknowledgements [hackaday], to be checked against Espressif's documentation.
  - Jitter of tens of milliseconds appears in several reports [esp32forum-udp] [espnow-issue]. At these figures,
    latency per neighbour stays comparable to the November Wi-Fi figure.
- **The compute figure is an estimate.** The 67 µs per point was derived, not measured as such (PR #284). The boards'
  bench (`bench-c5`) can measure it directly.

## A measurement for the hardware day (#340)

On 4 boards, about 15 minutes on top of #340's run:
1. Write the 41×41 heat plan twice with `dyne-split-plan`: `--split rect:2x2` and `--split rect:1x4`.
2. Run each for 200 steps with the perf log (#169) on, recording per board and per step the compute time and the wait
   for the neighbours' values.
3. Compare each board's measured compute plus wait with both receive models of `dyne_split::evaluate_with` (issue
   #361), given the measured compute per point and the measured round trip.
   - `ReceiveModel::Sequential` (the default, `evaluate`) sums the neighbours' latencies. At 2 ms per message it
     predicts 1×4 faster: 32.4 ms against 33.7 ms.
   - `ReceiveModel::Overlapped` takes the largest latency plus the summed radio time. It predicts 2×2 faster:
     31.7 ms against 32.4 ms.
   - The models disagree on this case (`crates/dyne-split/tests/receive.rs`), so the measured order of 2×2 and 1×4
     tells which one the boards follow.

Bit-exactness is not at stake: both splits give the same bits (docs/2026-12-12-bit-exact-conditions.md). Only the time
differs.

## Sources

- [aruba] Aruba, *Understanding 802.11 Medium Contention*: https://blogs.arubanetworks.com/?p=9300
- [ieee] *IEEE 802.11: CSMA/CA* (course material): https://showcase.uhi.ac.uk/atom/resources/ALCALA/network_architecture_security/ieee_csma.html
- [nime] *The Scalability of WiFi for Mobile Embedded Sensor Interfaces*, NIME 2020 (1 to 13 ESP32s on one network): https://www.nime.org/proceedings/2020/nime2020_paper14.pdf
- [hackaday] *Hello World for ESP-NOW*, latency and reliability testing (forum-level): https://hackaday.io/project/164132-hello-world-for-esp-now/log/160572-latency-and-reliability-testing
- [esp32forum] *ESPNOW slower than expected RTT* (forum): https://esp32.com/viewtopic.php?p=151325
- [esp32forum-udp] *UDP packet delays* (forum): https://esp32.com/viewtopic.php?p=97001
- [espnow-issue] espressif/esp-now issue 115 (forum-level): https://github.com/espressif/esp-now/issues/115
