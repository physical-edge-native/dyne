# What the boards' step loop implies for the receive model

Issue #433. Written by an AI assistant (Claude Code), 2026-12-16. This note reads code only; nothing was measured.

## Why

dyne-split's cost model has two ways to add up a device's receive time (`ReceiveModel` in
`crates/dyne-split/src/lib.rs`, issue #361):

- **Sequential**: the sum over incoming links of `(latency + bytes / bytes_per_s) × resend`.
- **Overlapped**: the largest `latency × resend` among the incoming links, plus the sum of
  `bytes / bytes_per_s × resend`.

They rank the 41×41 heat splits on four boards differently. Sequential puts `rect:1x4` first and Overlapped puts
`rect:2x2` first (`docs/research/2026-12-15-grid-split-on-the-boards.md`). The hardware day (#340) measures both
shapes to decide. This note reads the firmware's step loop to see what to expect, and what to record so the
measurement can decide.

## What the step loop does

`dyne_v2_run_bsp` in `node-esp32/main/node_v2.c` runs one step as follows. Each board's solver is `split-actor`
for dyne-split plans.

1. **Send to every neighbour, back to back.** `send_step` reads the solver's outbox once and sends one datagram per
   link with `sendto`. It keeps a copy of each for resending.
2. **Use values that came early.** A value for this step that arrived during the previous step is delivered at
   once.
3. **Wait until every link has its value.** One UDP socket serves all links. `recvfrom` waits in slices of 20 ms
   (`V2_RECV_SLICE_MS`).
   - Each datagram is decoded, matched to its link and delivered to the solver's inbox as it arrives.
   - A link still missing after 100 ms (`V2_TIMEOUT_US`) has its value sent again, at most every 20 ms
     (`V2_RESEND_MIN_US`).
4. **Compute.** `dyne_step` runs only after all links have their values. Computing and waiting do not overlap
   inside a step.

Wi-Fi power saving is off (`esp_wifi_set_ps(WIFI_PS_NONE)` in `main.c`), so the radio does not sleep between
datagrams.

## What that implies

**The waits overlap.** All of a board's sends go out before it waits, and one socket collects whatever arrives, in
any order. So a board waits for the slowest of its neighbours, not for each in turn. That is the structure of the
**Overlapped** model. Nothing in the loop makes one link's message wait for another's.

**What a board does with each message adds up.** Decoding, matching and `deliver` (one call into the solver's
inbox) run once per message, one after another. That cost grows with the number of neighbours. Neither model has a
term for it: both count time on the network only. With 2 to 4 neighbours and messages of at most 170 values it is
small next to the solver's step, but it can be seen in the perf log (#169) as the time from a datagram's arrival to
the next one being taken.

**The radio is shared by all boards, not only by one board's links.** With the boards on one access point, every
datagram crosses the air twice: board to access point, then access point to board. All boards' datagrams take turns
on the same channel. Overlapped adds up airtime per receiving board only. It is therefore a lower bound twice over:
it leaves out the second hop, and it leaves out the other boards' traffic. Per step, `rect:1x4` sends 6 datagrams
and `rect:2x2` sends 8. When airtime matters, the channel as a whole carries 12 and 16 hops. That favours
`rect:1x4` by more than either model says.

**One lost datagram costs a whole timeout.** A lost value is sent again only after 100 ms. With steps predicted at
about 16 ms (`crates/dyne-split/examples/predict_board_steps.txt`, at the placeholder 100 ns per instruction), one
loss makes that step several times longer. The models' `× resend` factor spreads this as an average; on the boards
it comes as rare long steps. A mean step time over 200 steps can then be decided by a few losses rather than by the
split's shape.

## What to record on the hardware day

These all come from the firmware as it is (the perf log of #169, and the status counters). Nothing new is needed.

1. **Step time per step, not only the mean.** Compare the two shapes on the median, and count the steps longer than
   100 ms apart from the rest. Those are the resends.
2. **Resend counts** for each run: `resend` and `replay` in the status each board publishes when the run is done. If one shape had more losses, the
   comparison is between losses, not shapes.
3. **For each board and step: the time from its last send to its last receive**, from the perf log. Under
   Overlapped, it should follow the slowest neighbour. Under Sequential, it should grow with the number of
   neighbours: 1 at the ends of `rect:1x4` and 2 in the middle, 2 everywhere in `rect:2x2` (diagonal blocks are
   not linked: the stencil has five points).
4. **The access point's channel and the other networks on it**, written down. Other traffic on the channel adds to
   airtime and is outside both models.

If the median step follows the slowest neighbour and does not grow with the neighbour count, the boards follow
Overlapped. If the shapes differ by more than Overlapped predicts, in favour of `rect:1x4`, the shared channel is
the likely reason. The cost model would then need a third model that adds up airtime over all boards. That is not
proposed here before the measurement.

## Sources

- `node-esp32/main/node_v2.c`: `dyne_v2_run_bsp`, `send_step`, `deliver`, `V2_TIMEOUT_US`, `V2_RESEND_MIN_US`,
  `V2_RECV_SLICE_MS`.
- `node-esp32/main/main.c`: `wifi_up` (`WIFI_PS_NONE`).
- `crates/dyne-split/src/lib.rs`: `ReceiveModel`, `evaluate_with`.
- `docs/research/2026-12-15-grid-split-on-the-boards.md` (#359); the #340 comments of 2026-12-15 and 2026-12-16.
