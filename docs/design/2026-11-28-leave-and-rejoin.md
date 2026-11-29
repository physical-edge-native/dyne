# A device leaving and rejoining a 2D run: two modes

Date: 2026-11-28. Issues: #141 (this record), #131 (the whole task), #142 (`dyne-sim2d`), #143 (`node-esp32`),
#144 (hardware test). Decided by the maintainer on 2026-11-28 (physical-edge-native/pena-meta, `decisions/2026-11-28-leaving-and-rejoining.md`:
two modes, chosen per run). This replaces the single-mode choice of 2026-11-23 recorded in #131 and #141. The
details below were written by an AI assistant (Claude Code). The points marked **level 1** were decided by the
coordinator: the join step and the snapshot location on 2026-11-28 (#141), and who detects a leave on 2026-11-29
(#142), each as recommended (option (a)).

## Why

On 2026-11-21 a device whose battery was removed came back online after about 38 s, but could not rejoin the
computation: it had lost its state, did not know the current step, and its neighbours waited for it until the PC
stopped the run (#131). The 1D simulator already hands a device's state to a new instance (`--handover`) and lets a
device join mid-run (`--add`), both checked bit for bit; the 2D path that the devices run has neither.

## The two modes

The run configuration chooses one, for the whole run: `mode.rejoin` = `"wait"` (default) or `"continue"`.

| | Wait and restore | Continue and rejoin as new |
|---|---|---|
| While the device is away | its neighbours wait (the run stalls) | its neighbours close the shared edge and go on |
| When it returns | it restores a snapshot of its state and catches up | it starts as a new device and joins at an agreed step |
| Result | bit-exact with a run without the fault | not bit-exact with a fault-free run; bit-exact with a simulator run that applies the same leave and join steps |
| For | experiments where the bit-exact claim matters | uses that cannot stop, e.g. a robot leg (erg) |

`"wait"` is the default because it is what the devices do today up to the restore, and it keeps the bit-exact claim.

## Continue and rejoin as new

1. **Detecting the leave (amended 2026-11-28, #142; level 1, decided by the coordinator on 2026-11-29: (a)).** The first version
   of this record let each neighbour decide on its own after waiting `mode.stall_ms`. The simulator showed that this
   cascades:
   - while the failed device's neighbours wait `stall_ms` for it, *their* neighbours wait just as long for them;
   - they then close their faces to devices that are alive, and those faces stay closed;
   - in a 2×2 run with device 1 failing, devices 0, 2 and 3 cut all their links to each other (`dyne-sim2d --detect
     neighbour`, pinned in CI as `detect_cascade`).

   A device cannot tell a failed neighbour from one that is only waiting, because a waiting device sends nothing new.
   - **(a) Decided: the PC decides, from the devices' heartbeats.** A device that publishes nothing for
     `mode.stall_ms` is gone; a device that is only waiting keeps publishing its status (and its `stall` reports).
     The PC announces to each neighbour of the gone device `{"leave": {"node": i}}`. Each neighbour closes the face
     from the first step for which it does not have that device's values:
     - the step it is waiting at, if it is waiting for that face (it has already sent its own values of that step);
     - otherwise the next step.

     This uses the same role of the PC as the join announcement (item 5) and no new message kind.
     `dyne-sim2d --detect pc` (the default) does this.

     **Limit:** without the PC, a failed device is not dropped. Its neighbours wait (they stall and report it) and
     do not compute wrong values. This limit is to be stated in the documentation's Status and limits when the
     firmware side (#143) lands.
   - (b) Not chosen for now: a liveness reply in the receive rules. It can be proposed later as its own issue, if
     running without the PC must handle a leave. A waiting device answers a message for a future step with its
     copy for the current step, and a device closes a face only after receiving nothing at all on it for `stall_ms`.
     This keeps the decision on the devices, but changes the receive rules that the firmware and the simulator share
     (`docs/2026-11-15-sim2d-loss-jitter.md`), and would need its own design record. `dyne-sim2d --detect neighbour`
     and the pinned CI case `detect_cascade` stay as the record of why each neighbour must not decide alone.

   Either way, two neighbours of the same device may close at different steps, for example when the device sent
   step `s` to one of them before it lost power. This is allowed: what is recorded and replayed is the step per
   (device, face), not one step per departed device. A face closed while waiting at step `s` has already sent its
   values of step `s`: from `s` on it stops receiving, and from `s + 1` it stops sending. The lockstep reference in
   `dyne-sim2d` models this.
2. **The closed edge.** The face switches from `interface` to `zero_grad` (no flow across it), the same default as
   the 1D simulator's unobserved border (`--unobserved-bc`, default zero-gradient). The switch uses `dyne_set_face`
   without re-initialising: the 2D solvers (`heat2d-actor`, `wave2d-actor`, `sdf2d-grid-actor`) store a face's kind
   and use it at the next step, so the device keeps its own values. The shape solver treats a non-interface face as
   "no information", as it does at the outer walls today.
3. **The missing region in the output.** The departed device's region has no values while it is away. Outputs that
   collect the field (the PC's live view, records, exports) show it as not observed, as for regions no device covers.
   The exports already treat regions no sensor has seen as solid (USD) or leave them out.
4. **The returning device's state.** It starts as a new device: `dyne_init2d` with the run's configuration, so its
   region holds the run's initial values (for the shape solver: no information yet). This is the 1D simulator's
   `--join-init blank`. Starting from the neighbours' border values (the 1D `warm` join) is left for later, because
   its result has no simple bit-exact check.
5. **Agreeing on the join step (level 1, decided by the coordinator on 2026-11-28: (a)).** The returning device and its neighbours must start
   exchanging at the same step `J`. Otherwise one side would use the closed edge and the other the exchanged values.
   - **(a) Decided: the PC announces `J` in a configuration update.** After the reboot the device reports
     `configured`, as it does today. The PC reads the neighbours' latest reported step `k`. It sends the device and
     its neighbours `{"join": {"node": i, "step": J}}` with `J = k + mode.join_margin` (default: steps covering
     5 s). The device runs no steps before `J`. From `J` on, the neighbours switch the face back to `interface` and
     the device exchanges normally. This uses only the PC's existing role (sending configuration) and no new
     message kind.
   - (b) Peer-only: the device reads the step number in its neighbours' border messages and announces `J` itself.
     This needs either a new message kind or neighbours that keep sending to a departed device, and a rule for
     messages of future steps. A new message kind changes the wire format, so it needs a pena-meta proposal first.
     Possible later, if the PC should not be needed for a rejoin.
6. **What is recorded** (for replay in `dyne-sim2d`, #142). Each device publishes, in its existing status messages:
   - `{"left": {"face": f, "step": s}}` when it closes a face;
   - `{"joined": {"face": f, "step": J}}` when it opens it again.

   The returning device publishes `{"rejoined": {"step": J}}`. `scripts/hw_replay.py` turns these into lines of the
   replay input, `leave N face step` and `join N step`. `dyne-sim2d` applies them at exactly those steps. The check
   is that every device's state hashes equal the replay's, bit for bit (as for range frames and IMU samples today).
7. **In `dyne-sim2d`** (#142):
   - `--leave node@step` and `--rejoin node@step`: every neighbour closes its face at `step`;
   - a detection mode, `--fail node@step` and `--return node@ms`. The leave is announced by the PC after
     `--detect-ms` of virtual time (`--detect pc`, default) or decided by each neighbour (`--detect neighbour`). The
     join step is the neighbours' latest step plus `--join-margin`. It is deterministic under the simulator's seeded
     loss and delay;
   - the replay lines above;
   - the reference for the bit-exact check is a run that applies the same per-face steps.

## Wait and restore

1. **While away.** The neighbours wait, as today, and keep publishing `stall` reports every `stall_ms`.
2. **Snapshots (level 1, decided by the coordinator on 2026-11-28: (a)).** A device saves its state every `mode.snapshot_every` steps (default
   0 = off; this mode requires it).
   - **(a) Decided: in its own flash.** A dedicated partition holds two slots, written in turn, so that a power
     loss during a write leaves the older slot valid. Each slot holds the step, the solver's state and a CRC-32 over
     both. For about 50 steps between snapshots, the number of flash writes stays far within the flash's endurance.
   - (b) On the PC, sent over MQTT. Uses no flash, but the restore then depends on the PC, and the transfer competes
     with the measured traffic (MQTT is about one message per second per device, #114).
   - (c) On a neighbour. No flash and no PC, but it needs a new message kind (pena-meta proposal) and memory on the
     neighbour.
3. **Catching up.** The restored device is at step `S` (its snapshot); its neighbours wait at step `s ≥ S`. To
   recompute steps `S` to `s − 1` it needs the border values its neighbours sent for those steps. Each device
   therefore keeps its last `mode.snapshot_every` outgoing border messages per face (a ring buffer). When asked for an
   older step, it resends that message from the ring, as it already answers duplicates of the current step. The
   restored device then computes steps `S` to `s − 1` without new sensor input, and the run continues at `s`.
   - The sensor input of those steps (range frames, IMU samples) is lost with the device's memory, so the result is
     bit-exact with a fault-free run only for solvers whose steps do not take sensor input, or when the snapshot is
     taken every step.
   - Recording the sensor input with the snapshot would remove this limit, at the cost of flash. **This limit is new
     in this record: the 2026-11-28 decision's "bit-exact with a run without the fault" holds without qualification
     only in those cases.**
4. **Solver interface.** Saving and restoring a state needs every solver to export its whole state. `heat2d-actor`
   has `dyne_get`/`dyne_set` for its field. `sdf2d-grid-actor` also keeps per-face auxiliary values that it can read
   (`dyne_get_aux`) but not set. A pair `dyne_state_len`/`dyne_state_read`/`dyne_state_write` would be an append-only
   addition to the solver interface. Under the coordinator's rule of 2026-11-27 (#194) that is an addition, not a
   contract change, but it touches `abi.rs`, so the maintainer merges it.
5. **In `dyne-sim2d`:** `--handover node@leave:rejoin` as in 1D (the state moves to a new instance). It checks
   bit-exact equality with the run without the fault.

## Order of the work

1. `dyne-sim2d`, continue mode, with replay lines and CI checks (#142). It needs no answer to the level-1 points:
   the simulator applies given steps.
2. `node-esp32`, continue mode (#143), after the join-step answer.
3. Hardware test of the continue mode (#144).
4. Wait and restore: solver state export, `dyne-sim2d --handover`, then the firmware snapshot. These are new issues
   to open once the snapshot location is answered.

## Other options considered

- Warm join (rebuild the region from the neighbours' border values): shorter stall and better first values, but no
  simple bit-exact check (option (b) of the 2026-11-28 decision, not chosen).
- One leave step per departed device, agreed between its neighbours: needs a round of agreement while the device is
  already gone, and adds nothing to the replay, which works per face.
- A neighbour copying the departed device's last border values instead of closing the face: keeps the old values
  fixed, which acts as a fixed-value wall at a stale temperature, and is harder to explain than "no flow".
