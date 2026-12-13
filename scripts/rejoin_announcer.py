"""PC side of a device leaving and rejoining a 2D run on the devices (GitHub issue #143).

Written by an AI assistant (Claude Code), 2026-11-29. Rules: docs/design/2026-11-28-leave-and-rejoin.md (continue mode)
and the coordinator's answers on #141 and #142: the PC decides that a device is gone and announces the join step.

What it does, for a run started with scripts/wave2d_cluster.py (same layout and node ids):

- A device is gone when the broker publishes its last will, {"state":"offline"} on dyne/node/<id>/status. A device
  that only waits for a neighbour stays connected and keeps publishing (stall reports, rt), so it is not taken for
  gone (detection by each neighbour after stall_ms cascades; dyne-sim2d --detect neighbour, CI case detect_cascade).
  A device that reconnects ({"state":"online"}) while the run still counted it as running has rebooted without the
  broker noticing; it is treated as gone and back at once.
- Leave: each neighbour gets {"cmd":"leave","iface":j} on dyne/ctl/<its id> (j = the interface it shares with the
  gone device); it closes that face from the first step for which it lacks the device's values
  (node-esp32/main/dyne_member_core.c).
- Back: when the device reports online or configured, the neighbours are asked for a report ({"cmd":"report"}).
  After --report-wait seconds the join step is J = the neighbours' latest step + the steps covering --margin seconds
  (step time from their rt reports). The device gets {"cmd":"join","step":J} and each neighbour
  {"cmd":"join","iface":j,"step":J}.

Steps seen: an rt report of step s means the device is at s + 1; a running status carries the next step; a stall
report carries the step the device waits at.

Usage:
  python scripts/rejoin_announcer.py --broker 192.168.10.2 --layout 3x2 --ids 40,140,192,200,232,236 [--margin 5]
  python scripts/rejoin_announcer.py --self-test      (no broker; checked in scripts/ci-check.sh)
MQTT: paho-mqtt when installed, otherwise scripts/dyne_mqtt_lite.py (--mqtt).
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wave2d_expected as wx  # noqa: E402


class Announcer:
    """The decisions, without MQTT: each on_* method returns a list of (node id, ctl command) to publish."""

    def __init__(self, px, py, ids, margin_s=5.0, report_wait_s=3.0, step_s=1.0):
        assert len(ids) == px * py, "one node id per region"
        self.ids = list(ids)
        self.idx_of = {nid: i for i, nid in enumerate(ids)}
        self.faces = [wx.faces(px, py, bx, by) for by in range(py) for bx in range(px)]
        self.margin_s = margin_s
        self.report_wait_s = report_wait_s
        self.step_s = step_s
        n = len(ids)
        self.at = [0] * n          # latest known step each device is at
        self.gone = [False] * n
        self.state = [None] * n    # last state seen
        self.join_req = {}         # idx -> time the report was requested
        self.log = []

    def neighbours(self, i):
        return [f for f in self.faces[i] if f is not None]  # (iface id, peer idx)

    def _seen(self, i, step):
        if isinstance(step, int) and step > self.at[i]:
            self.at[i] = step

    def _leave(self, i, t):
        self.gone[i] = True
        self.log.append(f"t={t:.1f} leave: region {i} (node {self.ids[i]}) is gone")
        return [(self.ids[p], {"cmd": "leave", "iface": j}) for j, p in self.neighbours(i) if not self.gone[p]]

    def _back(self, i, t):
        self.join_req[i] = t
        self.log.append(f"t={t:.1f} back: region {i} (node {self.ids[i]}); asking its neighbours for their step")
        return [(self.ids[p], {"cmd": "report"}) for _, p in self.neighbours(i) if not self.gone[p]]

    def on_status(self, nid, d, t):
        i = self.idx_of.get(nid)
        if i is None or not isinstance(d, dict):
            return []
        st = d.get("state")
        self._seen(i, d.get("step"))
        out = []
        if st == "offline" and not self.gone[i]:
            out = self._leave(i, t)
        elif st in ("online", "configured") and self.gone[i] and i not in self.join_req:
            out = self._back(i, t)
        elif st == "online" and not self.gone[i] and self.state[i] in ("running", "configured"):
            # rebooted before the broker noticed: gone and back at once
            out = self._leave(i, t) + self._back(i, t)
        if st:
            self.state[i] = st
        return out

    def on_rt(self, idx, d, t):
        if not (0 <= idx < len(self.ids)) or not isinstance(d, dict):
            return []
        if isinstance(d.get("step"), int):
            self._seen(idx, d["step"] + 1)
        ms = (d.get("step_ms") or {}).get("mean")
        if isinstance(ms, (int, float)) and ms > 0:
            self.step_s = ms / 1000.0
        return []

    def on_tick(self, t):
        out = []
        for i, t0 in sorted(self.join_req.items()):
            if t - t0 < self.report_wait_s:
                continue
            nb = [(j, p) for j, p in self.neighbours(i) if not self.gone[p]]
            latest = max([self.at[p] for _, p in nb], default=0)
            jstep = latest + max(1, math.ceil(self.margin_s / self.step_s))
            out.append((self.ids[i], {"cmd": "join", "step": jstep}))
            out += [(self.ids[p], {"cmd": "join", "iface": j, "step": jstep}) for j, p in nb]
            self.gone[i] = False
            self.at[i] = jstep
            del self.join_req[i]
            self.log.append(f"t={t:.1f} join: region {i} (node {self.ids[i]}) joins at step {jstep} "
                            f"(neighbours' latest {latest}, margin {self.margin_s:g} s at {self.step_s:g} s per step)")
        return out


def self_test():
    """A scripted 2x2 run (regions 0..3, node ids 11..14); returns the number of failed checks."""
    bad = 0

    def check(cond, what):
        nonlocal bad
        if not cond:
            bad += 1
            print("  NG:", what)

    a = Announcer(2, 2, [11, 12, 13, 14], margin_s=5.0, report_wait_s=3.0)
    # interfaces of the 2x2 split (wave2d_expected.faces): 0 = 0|1, 1 = 2|3, 2 = 0/2, 3 = 1/3
    for i in range(4):
        a.on_status(11 + i, {"state": "running", "step": 1}, 0.0)
        a.on_rt(i, {"step": 99, "step_ms": {"mean": 100.0}}, 9.0)
    check(a.step_s == 0.1, "step time from rt")
    # region 1 loses power; its neighbours 0 and 3 stall at step 100 and stay connected
    check(a.on_status(11, {"state": "running", "stall": True, "step": 100, "missing": [0]}, 10.0) == [],
          "a stall report is not a leave")
    out = a.on_status(12, {"state": "offline", "reason": "lwt"}, 12.0)
    check(out == [(11, {"cmd": "leave", "iface": 0}), (14, {"cmd": "leave", "iface": 3})], f"leave to 0 and 3: {out}")
    check(a.on_status(12, {"state": "offline", "reason": "lwt"}, 12.5) == [], "a repeated offline is ignored")
    check(a.on_status(99, {"state": "offline"}, 12.5) == [], "a node outside the run is ignored")
    # the neighbours go on
    a.on_rt(0, {"step": 119}, 14.0)
    a.on_rt(3, {"step": 121}, 14.0)
    # region 1 is back
    out = a.on_status(12, {"state": "online"}, 20.0)
    check(out == [(11, {"cmd": "report"}), (14, {"cmd": "report"})], f"report requested from 0 and 3: {out}")
    check(a.on_tick(21.0) == [], "no join before the report wait")
    a.on_rt(0, {"step": 189}, 22.0)
    a.on_rt(3, {"step": 190}, 22.5)
    out = a.on_tick(23.0)
    want = [(12, {"cmd": "join", "step": 241}), (11, {"cmd": "join", "iface": 0, "step": 241}),
            (14, {"cmd": "join", "iface": 3, "step": 241})]
    check(out == want, f"join at 191 + 5 s / 0.1 s = 241: {out}")
    check(a.on_tick(30.0) == [], "join announced once")
    # region 2 reboots so fast that the broker never published its last will
    a.on_status(13, {"state": "running", "step": 250}, 40.0)
    out = a.on_status(13, {"state": "online"}, 41.0)
    # region 2's faces in order W, E, S, N: east to region 3 (interface 1), south to region 0 (interface 2)
    check(out[:2] == [(14, {"cmd": "leave", "iface": 1}), (11, {"cmd": "leave", "iface": 2})]
          and out[2:] == [(14, {"cmd": "report"}), (11, {"cmd": "report"})], f"fast reboot: leave and back: {out}")
    for line in a.log:
        print(" ", line)
    return bad


def run(args):
    import dyne_mqtt_lite
    mqtt = dyne_mqtt_lite.pick(args.mqtt)
    px, py = (int(v) for v in args.layout.lower().split("x"))
    ids = [int(v) for v in args.ids.split(",")]
    a = Announcer(px, py, ids, args.margin, args.report_wait)
    pending = []

    def on_msg(cl, u, m):
        try:
            d = json.loads(m.payload) if m.payload else None
        except ValueError:
            return
        p = m.topic.split("/")
        if len(p) == 4 and p[1] == "node" and p[3] == "status":
            pending.extend(a.on_status(int(p[2]), d, time.time()))
        elif len(p) == 4 and p[1] == "node" and p[3] == "rt":
            pending.extend(a.on_rt(int(p[2]), d, time.time()))

    cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dyne-rejoin-{os.getpid()}")
    cl.on_message = on_msg
    cl.on_connect = lambda c, u, f, rc, p=None: c.subscribe([("dyne/node/+/status", 1), ("dyne/node/+/rt", 0)])
    cl.connect(args.broker, args.mqtt_port, 60)
    cl.loop_start()
    t_end = time.time() + args.duration if args.duration > 0 else None
    shown = 0
    try:
        while t_end is None or time.time() < t_end:
            time.sleep(0.2)
            pending.extend(a.on_tick(time.time()))
            while pending:
                nid, cmd = pending.pop(0)
                cl.publish(f"dyne/ctl/{nid}", json.dumps(cmd), qos=1, retain=False)
                print(f"  -> dyne/ctl/{nid} {json.dumps(cmd)}", flush=True)
            for line in a.log[shown:]:
                print(line, flush=True)
            shown = len(a.log)
    except KeyboardInterrupt:
        pass
    cl.loop_stop()
    cl.disconnect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--broker", default="127.0.0.1")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt", default="auto", choices=["auto", "paho", "lite"])
    ap.add_argument("--layout", help="PXxPY, as for wave2d_cluster.py")
    ap.add_argument("--ids", help="node ids in region order, as for wave2d_cluster.py")
    ap.add_argument("--margin", type=float, default=5.0, help="seconds of steps between the report and the join")
    ap.add_argument("--report-wait", type=float, default=3.0, help="seconds to wait for the neighbours' reports")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = until Ctrl+C)")
    a = ap.parse_args()
    if a.self_test:
        bad = self_test()
        print("PASS" if bad == 0 else "FAIL")
        sys.exit(1 if bad else 0)
    if not (a.layout and a.ids):
        ap.error("--layout and --ids are needed (or --self-test)")
    run(a)


if __name__ == "__main__":
    main()
