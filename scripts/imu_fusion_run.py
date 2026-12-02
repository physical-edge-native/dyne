#!/usr/bin/env python3
"""Configure and start the IMU fusion run on the devices (GitHub issue #194, step 4).

The devices carry accelerometer/gyroscope modules on one board, as on 2026-11-21. Each runs the fusion solver
(crates/imu-fusion-actor) and exchanges values only with its neighbours. This tool sends each device its configuration
over MQTT (retained dyne/cfg/<id>), checks the acks, and starts the run. Record the run with
`scripts/hw_replay.py record` in another window, started before this tool.

Layout: the devices form a chain in the order of --nodes: device i has interfaces to i-1 (west face) and i+1 (east
face). This is the 7 x 1 split of dyne-sim2d, so `hw_replay.py check` can replay the record and compare the devices'
results bit for bit. A ring cannot be replayed that way: dyne-sim2d splits a grid and has no wrap-around interface.

What each device gets (the firmware's configuration format is in node-esp32/main/node_v2.c):
  cluster   dt (default 0.02 s), steps (default 300 s / dt), step_period_ms = dt
  node      idx = position in --nodes
  field2d   a 1 x 1 block at (idx, 0), h 1; faces w/e = interface or outer; the solver ignores the grid values
  field2d.cfg  solver settings (crates/dyne-wire/src/abi.rs, module imu):
            0 CFG_EPOCH_STEPS   = --epoch (default 50: windows of 1 s at dt 0.02, as in scripts/imu_record_replay.py)
            1 CFG_TIME_MODE     = 0 (time stamps)
            5 CFG_GYRO_CAL_EPOCHS = --gyro-cal (default 0)
            6 CFG_CONSENSUS     = 1 (dynamic)
            7 CFG_OFFSET_EPOCHS = --offset-epochs (default 10: keep the board still for the first 10 windows)
            8 CFG_DEVICES       = number of devices
  imu       t0_us: the same start time for every device (synchronised time), chosen by this tool as the first
            multiple of --grid-s at least --start-delay-s from now, unless --t0-us is given
  feed      imu = true;  replay.log = true (so hw_replay.py record gets actor_setup and imu_fed)

Before: merge #210 (or use firmware with that solver), load the fusion solver on the devices, synchronise their
clocks (scripts/dyne_ntp_server.py), and start `hw_replay.py record`.

Usage (repository root):
  python scripts/imu_fusion_run.py run --broker <PC> --nodes 11,12,13,14,15,16,17 [--seconds 300]
  python scripts/imu_fusion_run.py config --nodes 11,...,17 --peers 11=10.0.0.11:7777,... --out cfgs/   (no MQTT)
  python scripts/imu_fusion_run.py replay-args --nodes 7 --seconds 300       (the dyne-sim2d arguments of the check)
  python scripts/imu_fusion_run.py selftest                                   (no hardware; scripts/ci-check.sh)

Written by an AI assistant (Claude Code) for issue #194.
"""
import argparse
import json
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wave2d_expected as wx  # noqa: E402  (faces: the same interface numbering as dyne-sim2d)

DT = 0.02
EPOCH = 50
OFFSET_EPOCHS = 10
UDP_PORT = 7777


def steps_for(seconds, dt=DT):
    return int(round(seconds / dt))


def auto_t0_us(now_us, start_delay_s, grid_s):
    """The first multiple of grid_s that is at least start_delay_s after now (µs)."""
    g = int(round(grid_s * 1e6))
    earliest = now_us + int(round(start_delay_s * 1e6))
    return -(-earliest // g) * g


def node_cfg(i, n, steps, peers, t0_us, dt=DT, epoch=EPOCH, offset_epochs=OFFSET_EPOCHS, gyro_cal=0, gen=1):
    """Configuration of device i (0-based position in the chain of n devices). peers: {position: 'ip:port'}."""
    f = wx.faces(n, 1, i, 0)
    faces = []
    for k, name in enumerate("wesn"):
        if f[k] is None:
            faces.append({"face": name, "key": "zero_grad"})
        else:
            faces.append({"face": name, "key": "interface", "iface": f[k][0]})
    cfg = [[0, epoch], [1, 0], [5, gyro_cal], [6, 1], [7, offset_epochs], [8, n]]
    return {
        "gen": gen,
        "cluster": {"steps": steps, "alpha": 1.0, "dt": dt, "step_period_ms": int(round(dt * 1000))},
        "node": {"idx": i},
        "field2d": {"nx": 1, "ny": 1, "ix0": i, "iy0": 0, "h": 1.0, "faces": faces, "cfg": cfg},
        "ifaces": [{"id": f[k][0], "peer": peers.get(f[k][1], f"<ip:port of position {f[k][1]}>")}
                   for k in range(4) if f[k] is not None],
        "mode": {"stall_ms": 10000},
        "feed": {"imu": True},
        "imu": {"t0_us": t0_us},
        "replay": {"log": True},
    }


def replay_args(n, seconds, dt=DT):
    """dyne-sim2d arguments for `hw_replay.py check <record> --wasm <imu_fusion_actor.wasm> -- <these>`."""
    # dyne-sim2d needs at least 3 x 3 grid points; the fusion solver ignores the grid, and the replay compares only dt
    # and which faces are interfaces (replay_setup_diff in crates/dyne-sim2d), so each device gets a 3 x 3 block there
    return ["--px", str(n), "--py", "1", "--nx", str(3 * n), "--ny", "3", "--dt", repr(dt),
            "--steps", str(steps_for(seconds, dt)), "--quiet"]


def check_cmd(n, seconds, dt=DT):
    return ("python scripts/hw_replay.py check <record.jsonl> "
            "--wasm crates/imu-fusion-actor/target/wasm32-unknown-unknown/release/imu_fusion_actor.wasm -- "
            + " ".join(replay_args(n, seconds, dt)))


def parse_peers(s):
    out = {}
    for item in (s or "").split(","):
        if item.strip():
            k, v = item.split("=", 1)
            out[int(k)] = v.strip()
    return out


# ------------------------------------------------------------------------------------------------ subcommands

def cmd_config(a):
    ids = [int(x) for x in a.nodes.split(",") if x.strip()]
    n = len(ids)
    by_id = parse_peers(a.peers)
    peers = {i: by_id[nid] for i, nid in enumerate(ids) if nid in by_id}
    t0 = a.t0_us or auto_t0_us(int(time.time() * 1e6), a.start_delay_s, a.grid_s)
    os.makedirs(a.out, exist_ok=True)
    for i, nid in enumerate(ids):
        c = node_cfg(i, n, steps_for(a.seconds, a.dt), peers, t0, a.dt, a.epoch, a.offset_epochs, a.gyro_cal)
        with open(os.path.join(a.out, f"cfg_node{nid}.json"), "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1)
    print(f"wrote {n} configurations to {a.out} (t0_us {t0})")
    print("check afterwards with:\n  " + check_cmd(n, a.seconds, a.dt))
    return 0


def cmd_replay_args(a):
    print(" ".join(replay_args(a.nodes, a.seconds, a.dt)))
    return 0


def cmd_run(a):
    import dyne_mqtt_lite
    import wave2d_cluster as wc

    ids = [int(x) for x in a.nodes.split(",") if x.strip()]
    n = len(ids)
    if n < 2 or len(set(ids)) != n:
        raise SystemExit("--nodes must list at least 2 different node ids, in chain order")
    mqtt = dyne_mqtt_lite.pick(a.mqtt)
    obs = wc.Observer(mqtt, a.broker, a.mqtt_port)
    try:
        time.sleep(a.wait)
        cache = wc.load_cache(a.cache)
        wc.update_cache(cache, obs, UDP_PORT)
        wc.save_cache(a.cache, cache)
        missing = [nid for nid in ids if nid not in cache]
        running = [nid for nid in ids if obs.status.get(nid, {}).get("state") == "running"]
        if missing or running:
            for nid in missing:
                print(f"NOT STARTED: node {nid}: IP unknown (no 'online' status; restart it so it reports again)")
            for nid in running:
                print(f"NOT STARTED: node {nid} is still running (stop it first: wave2d_cluster.py stop)")
            return 2
        peers = {i: f"{cache[nid]['ip']}:{cache[nid]['port']}" for i, nid in enumerate(ids)}
        t0 = a.t0_us or auto_t0_us(int(time.time() * 1e6), a.start_delay_s, a.grid_s)
        gen = int(time.time())
        steps = steps_for(a.seconds, a.dt)
        payloads = {nid: json.dumps(node_cfg(i, n, steps, peers, t0, a.dt, a.epoch, a.offset_epochs,
                                             a.gyro_cal, gen)).encode("utf-8") for i, nid in enumerate(ids)}
        run_dir = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + f"_imu{n}")
        os.makedirs(run_dir, exist_ok=True)
        for nid, p in payloads.items():
            with open(os.path.join(run_dir, f"cfg_node{nid}.json"), "wb") as f:
                f.write(p)
        t_cfg = time.time()
        for nid in ids:
            obs.publish(f"dyne/cfg/{nid}", payloads[nid], retain=True)
        acks = {}
        t_end = time.time() + a.ack_timeout
        while time.time() < t_end and len(acks) < n:
            ev, _ = obs.since(t_cfg)
            for _, topic, d in ev:
                p = topic.split("/")
                if len(p) == 4 and p[1] == "cfg" and p[3] == "ack" and int(p[2]) in payloads:
                    acks[int(p[2])] = d
            time.sleep(0.1)
        bad = []
        for i, nid in enumerate(ids):
            ack = acks.get(nid)
            want = f"0x{zlib.crc32(payloads[nid]) & 0xFFFFFFFF:08X}"
            if ack is None:
                bad.append(f"node {nid}: no ack within {a.ack_timeout:g} s")
            elif not ack.get("ok"):
                bad.append(f"node {nid}: configuration rejected: {ack.get('err')} "
                           "(fusion solver loaded? firmware with feed.imu?)")
            elif ack.get("gen") != gen or ack.get("idx") != i or ack.get("crc32") != want:
                bad.append(f"node {nid}: ack does not match (gen {ack.get('gen')} idx {ack.get('idx')} "
                           f"crc {ack.get('crc32')}; sent gen {gen} idx {i} crc {want})")
        if bad:
            for b in bad:
                print(f"NOT STARTED: {b}")
            return 2
        left = t0 / 1e6 - time.time()
        print(f"all {n} acks ok (gen {gen}); t0 {t0} us, {left:.1f} s from now; {steps} steps "
              f"({a.seconds:g} s); configurations in {run_dir}")
        if left < 2:
            print("NOT STARTED: t0 is too close; use a larger --start-delay-s")
            return 2
        if a.no_start:
            print("--no-start: configured, not started")
            return 0
        for nid in ids:
            obs.publish(f"dyne/ctl/{nid}", {"cmd": "start"})
        print(f"start sent. Keep the board still for the first {a.offset_epochs * a.epoch * a.dt:g} s after t0.")
        print("After the run, check the record bit for bit with:\n  " + check_cmd(n, a.seconds, a.dt))
        return 0
    finally:
        obs.close()


BC_KIND = {"dirichlet": 0, "interface": 1, "zero_grad": 2}  # crates/dyne-wire/src/abi.rs, module field2d


def firmware_setup(cfg, nid, cfg_calls):
    """The actor_setup record the firmware publishes for configuration cfg (node_v2.c, "replay":{"log":true}):
    faces as [kind, param] in the order W, E, S, N, and the initialisation values. cfg_calls: the dyne_cfg calls."""
    f2 = cfg["field2d"]
    faces = [[BC_KIND[f["key"]], f.get("iface", 0) if f["key"] == "interface" else 0] for f in f2["faces"]]
    return {"idx": cfg["node"]["idx"], "id": nid, "cfg": cfg_calls, "faces": faces,
            "init": {"nx": f2["nx"], "ny": f2["ny"], "ix0": f2["ix0"], "iy0": f2["iy0"], "h": f2["h"],
                     "alpha": cfg["cluster"]["alpha"], "dt": cfg["cluster"]["dt"]}, "trunc": False}


def replay_selftest(sim, wasm, work, n=7, steps=200):
    """The documented check command accepts a record whose actor_setup has this tool's faces and initialisation:
    a simulated run of the n-device chain (hw_replay.py synth-imu, then dyne-sim2d --replay-record), with each node's
    actor_setup replaced by the firmware's form of node_cfg (the dyne_cfg calls are kept, so the hashes stay valid),
    must give ALL PASS from hw_replay.py check with replay_args."""
    import subprocess
    os.makedirs(work, exist_ok=True)
    py, hr = sys.executable, os.path.join(HERE, "hw_replay.py")
    seconds = steps * DT
    args = replay_args(n, seconds)
    synth, txt, rec, rec2 = (os.path.join(work, x) for x in ("synth.jsonl", "synth.txt", "rec.jsonl", "rec_fw.jsonl"))
    subprocess.run([py, hr, "synth-imu", synth, "--nodes", str(n), "--steps", str(steps), "--dt", repr(DT),
                    "--epoch", str(EPOCH)], check=True, capture_output=True)
    subprocess.run([py, hr, "convert", synth, "--out", txt, "--steps", str(steps)], check=True, capture_output=True)
    subprocess.run([os.path.abspath(sim), "--wasm", wasm] + args + ["--replay", txt, "--replay-record", rec,
                                                                    "--replay-hash-every", "10"],
                   check=True, capture_output=True)
    cfgs = [node_cfg(i, n, steps, {}, 0) for i in range(n)]
    replaced = 0
    with open(rec, encoding="utf-8") as fi, open(rec2, "w", encoding="utf-8", newline="\n") as fo:
        for line in fi:
            r = json.loads(line)
            parts = r["topic"].split("/")
            if len(parts) == 4 and parts[3] == "actor_setup":
                i = int(r["payload"]["idx"])
                r["payload"] = firmware_setup(cfgs[i], int(parts[2]), r["payload"]["cfg"])
                replaced += 1
            fo.write(json.dumps(r) + "\n")
    out = subprocess.run([py, hr, "check", rec2, "--wasm", wasm, "--sim", sim, "--out", os.path.join(work, "chk"),
                          "--"] + args, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    ok = replaced == n and "ALL PASS (bit-exact with the nodes)" in out and "setup differs" not in out
    return ok, out


def cmd_selftest(a):
    ok = True

    def expect(name, cond, detail=""):
        nonlocal ok
        print(f"{name:<24} {'OK' if cond else 'FAIL'}" + ("" if cond else f"  {detail}"))
        ok &= bool(cond)

    n = 7
    peers = {i: f"10.0.0.{i + 10}:7777" for i in range(n)}
    cs = [node_cfg(i, n, steps_for(300), peers, 1_700_000_010_000_000) for i in range(n)]
    # the chain: the west face of i and the east face of i-1 are one interface id, ends are outer
    chain = all(cs[i]["field2d"]["faces"][0].get("iface") == cs[i - 1]["field2d"]["faces"][1].get("iface")
                for i in range(1, n))
    ends = cs[0]["field2d"]["faces"][0]["key"] == "zero_grad" and cs[-1]["field2d"]["faces"][1]["key"] == "zero_grad"
    expect("chain interfaces", chain and ends)
    ids = sorted({f["id"] for c in cs for f in c["ifaces"]})
    expect("interface ids", ids == list(range(n - 1)), ids)
    pe = all(f["peer"] == peers[i - 1 if f["id"] == i - 1 else i + 1] for i, c in enumerate(cs) for f in c["ifaces"])
    expect("peers", pe)
    want_cfg = [[0, 50], [1, 0], [5, 0], [6, 1], [7, 10], [8, 7]]
    expect("solver settings", all(c["field2d"]["cfg"] == want_cfg for c in cs), cs[0]["field2d"]["cfg"])
    expect("same t0", len({c["imu"]["t0_us"] for c in cs}) == 1)
    expect("steps and period", cs[0]["cluster"]["steps"] == 15000 and cs[0]["cluster"]["step_period_ms"] == 20)
    expect("feed and replay log", all(c["feed"] == {"imu": True} and c["replay"] == {"log": True} for c in cs))
    t0 = auto_t0_us(1_700_000_003_500_000, 15, 10)
    expect("auto t0", t0 == 1_700_000_020_000_000 and t0 % 10_000_000 == 0, t0)
    expect("replay args", replay_args(7, 300) == ["--px", "7", "--py", "1", "--nx", "21", "--ny", "3", "--dt", "0.02",
                                                 "--steps", "15000", "--quiet"], replay_args(7, 300))
    # the face numbering equals dyne-sim2d's split (wave2d_expected.faces is its copy)
    expect("faces = dyne-sim2d", [wx.faces(n, 1, i, 0) for i in range(n)][3] == [(2, 2), (3, 4), None, None])
    if a.sim and a.wasm:
        r_ok, out = replay_selftest(a.sim, a.wasm, a.work)
        expect("replay check (7 chain)", r_ok, "\n" + out)
    else:
        print(f"{'replay check (7 chain)':<24} SKIP (give --sim and --wasm)")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def run_opts(p):
        p.add_argument("--nodes", required=True, help="MQTT node ids in chain order (comma separated)")
        p.add_argument("--seconds", type=float, default=300.0, help="length of the run (default 300 s)")
        p.add_argument("--dt", type=float, default=DT)
        p.add_argument("--epoch", type=int, default=EPOCH, help="steps per window (default 50 = 1 s)")
        p.add_argument("--offset-epochs", type=int, default=OFFSET_EPOCHS,
                       help="windows to estimate each device's zero offset (board still; default 10)")
        p.add_argument("--gyro-cal", type=int, default=0, help="CFG_GYRO_CAL_EPOCHS of the tilt filter (default 0)")
        p.add_argument("--t0-us", type=int, default=0, help="start time (synchronised µs); default: chosen here")
        p.add_argument("--start-delay-s", type=float, default=15.0)
        p.add_argument("--grid-s", type=float, default=10.0)

    p = sub.add_parser("run", help="send the configurations, check the acks, start")
    run_opts(p)
    p.add_argument("--broker", required=True)
    p.add_argument("--mqtt-port", type=int, default=1883)
    p.add_argument("--mqtt", default="auto", choices=["auto", "paho", "lite"])
    p.add_argument("--cache", default=os.path.join(wx.ROOT, "wave2d_out", "nodes.json"),
                   help="node ip/port seen in online statuses (shared with wave2d_cluster.py)")
    p.add_argument("--wait", type=float, default=1.5)
    p.add_argument("--ack-timeout", type=float, default=10.0)
    p.add_argument("--no-start", action="store_true")
    p.add_argument("--out", default=os.path.join(wx.ROOT, "imu_fusion_out"))
    p = sub.add_parser("config", help="write the configurations to files (no MQTT)")
    run_opts(p)
    p.add_argument("--peers", default="", help="id=ip:port,... (default: placeholders)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("replay-args", help="print the dyne-sim2d arguments of the replay check")
    p.add_argument("--nodes", type=int, default=7)
    p.add_argument("--seconds", type=float, default=300.0)
    p.add_argument("--dt", type=float, default=DT)
    p = sub.add_parser("selftest", help="check the configurations on fixed values (no hardware)")
    p.add_argument("--sim", help="dyne-sim2d (with --wasm: also check the replay command on a simulated record)")
    p.add_argument("--wasm", help="the fusion solver (imu_fusion_actor.wasm)")
    p.add_argument("--work", default=os.path.join(wx.ROOT, "target", "ci-imu-fusion-run"))
    a = ap.parse_args()
    return {"run": cmd_run, "config": cmd_config, "replay-args": cmd_replay_args, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
