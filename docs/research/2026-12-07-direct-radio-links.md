# Direct radio links between neighbours (ESP-NOW) instead of the access point: what to expect (notes for #70)

Written by an AI assistant (Claude Code) in a scheduled night run on 2026-12-07, from the project's own hardware
records (#42, `docs/STATUS.md`), Espressif's documentation and forum reports found by web search. Statements marked
*(snippet)* come only from search results and should be checked in the full text before any public use. #70 is a
proposal whose adoption is not decided; these notes are input for that decision.

## Question

#70 proposes sending border messages directly between neighbouring devices (ESP-NOW, or IEEE 802.15.4) instead of
through the access point and the PC-side path. The motivation is to cut the exchange delay several-fold. The first step
it names is to measure that delay. Before spending hardware time:

1. How large is the radio part of today's exchange delay?
2. What do direct links offer on paper, and what limits apply to Dyne's message sizes?
3. What should be measured first?

## 1. What the project has already measured (2026-11-17, 4 × ESP32-DevKitC-VE, issue #42)

| Quantity | Median | Tail |
|---|---|---|
| Round trip device ↔ access point ↔ PC (time-sync exchange) | 4.1–4.3 ms (minimum 2.6–3.6 ms) | – |
| Exchange wait per step, 2 × 2 wave run (step time − compute time, 100-step means) | 17.5–19.7 ms | – |
| Exchange wait of single steps (`--rt-every 1`) | 20.9–27.5 ms | p95 26–35 ms, max 126–155 ms |
| Compute per step (41 × 41 patch, interpreter) | 107.7–113.7 ms | – |

The record already concludes: *the exchange wait is several times the round trip, so the wait per step is dominated by
something other than the radio round trip (e.g. scheduling of the data-plane task or UDP handling on the device)*.

**Consequence for #70:** even if direct links made the radio part free, the median wait would fall by about 4 ms of
about 20 ms. The larger share, about 15 ms plus the tail to 150 ms, is somewhere else. The several-fold gain #70 hopes
for cannot come from the radio path alone.

## 2. Direct links on paper

**ESP-NOW limits** *(snippet: [ESP-FAQ, ESP-NOW](https://docs.espressif.com/projects/esp-faq/en/latest/application-solution/esp-now.html))*:
- Payload 250 bytes per packet (v1.0), or 1,470 bytes (v2.0, from ESP-IDF v5.4; the node firmware uses ESP-IDF 5.5.5).
  In a network that mixes v1.0 and v2.0 devices, senders should stay within 250 bytes.
- ESP-NOW must use the same channel as the access point the device is connected to.

**Dyne's border messages against those limits** (wire format v2: a 24-byte header, then the payload):

| Solver | Payload per face per step | Fits v1.0 (250 B)? |
|---|---|---|
| 2D wave on a 41-point border, one value per point | 41 × 8 = 328 B + 8 B + header | no: needs v2.0 or two packets |
| IMU fusion (`PER_POINT` = 8 values) | 64 B + 8 B + header | yes |
| Vibration (`vib-actor`, up to 5 records of 7 values; in review in #278) | up to 280 B + 8 B + header | no at 5 records; yes at 3 or fewer |

**Latency, anecdotal** *(snippets: [esp32.com forum, ESP-NOW round trip](https://esp32.com/viewtopic.php?p=151325); [Hackaday.io latency test](https://hackaday.io/project/164132-hello-world-for-esp-now/log/160572-latency-and-reliability-testing))*:
- A forum user measured a minimum round trip of about 6 ms with 250-byte payloads at the default settings. Another got
  0.69 ms after turning off Wi-Fi AMPDU and fixing the bit rate through an internal call that the same thread calls
  deprecated.
- At the default 1 Mbps, 250 bytes take about 2 ms of airtime each way (a forum estimate, consistent with 250 × 8 / 1 Mbps).
- A university project measured up to 549 kB/s at a fixed 24 Mbps rate *(snippet: [NTU project page](https://blogs.ntu.edu.sg/ps9888-2020-g16/?p=93))*.

So, at default settings, ESP-NOW's round trip is of the same order as today's 4 ms access-point round trip. It is
clearly faster only with tuning that uses an internal, deprecated call.

**Coexistence with Wi-Fi** *(snippet: [ESP-IDF RF coexistence](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-guides/coexist.html))*:
the ESP32 has one 2.4 GHz radio, shared by time division. Receiving ESP-NOW is listed as supported and stable in station
mode. Dyne's devices would still need the access point for configuration, time sync and publishing, so the realistic
case is station mode plus ESP-NOW on the access point's channel, which shares airtime with everything else on that
channel.

## 3. What to measure first (proposal; for the coordinator to order)

1. **Where the 15 ms goes** ([#51](https://github.com/physical-edge-native/dyne/issues/51), the time-budget issue, and
   the run log of #167). Time stamps at send, at UDP receive, at inbox write and at step start on the devices would show
   whether the wait is the neighbour still computing, task scheduling, or message handling. This needs firmware logging
   and a hardware run, but no new radio code. If the 15 ms is scheduling or handling, fixing that helps both transports.
2. **Only then a direct-link test:** two devices on a desk, station mode plus ESP-NOW on the access point's channel,
   payloads of 72, 250 and 400 bytes (v2.0), at default settings. Report the round trip as p50, p95 and p99, side by side
   with the access-point path measured the same way.
3. Keep the wire format unchanged in any transport option, as #70 already says: ESP-NOW would carry the same bytes, so
   the bit-for-bit checks do not change.

## Reading for #70 (level 0, an estimate)

- On today's numbers, direct links can save about 4 ms of a 20 ms median wait. They are not the first lever.
- Direct links have other merits that #70's own background mentions and these notes do not weigh: radio neighbours
  equal physical neighbours, and runs without an access point or PC (also related to #245, a run with no outside
  connection). Those belong in the adoption decision too.
- The 250-byte limit of ESP-NOW v1.0 is a real constraint for the wave solver's borders. v2.0 removes it, but all
  devices must then run v2.0.

## Sources

- This repository: #42 (hardware record of 2026-11-17, in its comment), `docs/STATUS.md` (2026-11-17 entry),
  `docs/2026-11-16-wave2d-cluster-runbook.md` §3.4 (how the delay is recorded).
- [ESP-FAQ: ESP-NOW](https://docs.espressif.com/projects/esp-faq/en/latest/application-solution/esp-now.html)
- [ESP-IDF v5.5: RF coexistence](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-guides/coexist.html)
- [esp32.com: ESP-NOW slower than expected round trip time](https://esp32.com/viewtopic.php?p=151325)
- [Hackaday.io: ESP-NOW latency and reliability testing](https://hackaday.io/project/164132-hello-world-for-esp-now/log/160572-latency-and-reliability-testing)
- [NTU project page, ESP-NOW throughput](https://blogs.ntu.edu.sg/ps9888-2020-g16/?p=93)
