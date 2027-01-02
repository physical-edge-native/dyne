#!/usr/bin/env python3
"""One command for the hardware day of split parts on real boards (issue #581, for #573, #574 and #575).

  python scripts/hwday_parts.py --broker 192.168.50.2 --nodes 11,12,13
  python scripts/hwday_parts.py --broker 192.168.50.2 --nodes 11,12,13 --only heat,model      (some cases again)
  python scripts/hwday_parts.py --broker 192.168.50.2 --nodes 11,12,13 --check                (only looks; runs nothing)
  python scripts/hwday_parts.py --broker 192.168.50.2 --nodes 11,12,13 --live                 (issue #618, see below)
  python scripts/hwday_parts.py --practice                                       (without boards, all on this PC; no times)

For every case it splits a small problem over the boards (`dyne partition`), writes their messages and expected checksums
(`dyne-split-boards`), sends every board its file (`dyne_ota.py actor`), sends the messages, starts, waits, and compares
every board's checksum with the run on one device. For `model`, `demo` and `poisson` this PC takes part as the global model or
component. One case failing does not stop the next.

  heat     heat conduction                      wave     the wave equation
  loss     heat, each board drops 30 % of what it receives
  room     airflow in three dimensions (lattice Boltzmann)
  demo     small models of the size of the demo's first one (width 8, 21 places per board on 3 boards), untrained weights
  model    small models of a converted model    poisson  a Poisson problem
  motion   prediction by constant velocity, 25 patches per board, at most 700 rows of cells compared per step (issue #656)
  motionfull  the same with every shift in full: about 1.4 s per step

With `--live` two other cases run instead (issue #618): a model of the demo's size that gets new made-up values from this PC ten
times per second. What the boards used and computed is recorded and computed again on this PC, and must have the same bits.

  live      150 uses, one every 200 ms          livefast  300 uses, one after the other: the shortest time of a use

It writes hwday_out/<time>_parts/results.md, the text to paste into the issue, and results.json. The times are means the
boards report: `compute` is dyne_step alone, `exchange` the rest of a call (send, wait, receive). For `model` and `demo` the time of
one use of the model is stated too.

Build the two programs first: cargo build --release -p dyne-split
Standard library only (paho-mqtt is used if it is there). Written by an AI assistant (Claude Code), 2027-01-01.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import shutil
import socket
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import dyne_mqtt_lite  # noqa: E402
from dyne_ota import guess_host, start_http  # noqa: E402
from wave2d_cluster import Observer  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""
GRID = '[problem]\nkind = "{kind}"\ngrid = [18, 8]\nspacing = 0.1\ndt = 0.0025\nsteps = 200\n[coefficients]\n{coefficient}\n'
TRAINED = ["--ai-mode", "structure-native", "--direct-conversion", "forbid", "--metric-threshold", "none",
           "--max-steps", "5", "--data-gen", "seed=3,count=16", "--allow-unverified"]
CASES = {
    "heat": dict(problem=GRID.format(kind="heat", coefficient="alpha = 0.5")),
    "wave": dict(problem=GRID.format(kind="wave", coefficient="c = 1.0")),
    "loss": dict(problem=GRID.format(kind="heat", coefficient="alpha = 0.5"), mode={"test_drop": 0.3}),
    "room": dict(problem='[problem]\nkind = "lbm"\ngrid = [8, 6, 6]\nspacing = 0.1\ndt = 0.01\nsteps = 20\n'
                         '[coefficients]\ntau = 0.8\n'),
    "model": dict(problem='[problem]\nkind = "heat"\ngrid = [6, 2]\nspacing = 0.05\ndt = 0.001\nsteps = 50\n'
                          '[coefficients]\nalpha = 0.5\n', options=TRAINED, calls=2),
    "demo": dict(untrained="9x7,3,8", uses=50, calls=2),
    "poisson": dict(problem='[problem]\nkind = "poisson"\ngrid = [6, 5]\nspacing = 0.1\ndt = 1\nsteps = 1\n'
                            '[boundary]\nkind = "fixed"\n', options=["--set", "solve_tolerance=1/100"], calls=3),
    "motion": dict(motion="50,700", calls=1),
    "motionfull": dict(motion="10,full", calls=1),
}
# new input at every use (issue #618): (uses, ms between them)
LIVE = {
    "live": dict(untrained="9x7,3,8", live=(150, 200), calls=2),
    "livefast": dict(untrained="9x7,3,8", live=(300, 0), calls=2),
}
FEED_MS = 100


def uses_options(case):
    """What `dyne-split-boards` is told about the number of uses, the same for the files and for the global model."""
    if "live" in case:
        return ["--live", str(case["live"][0]), "--period-ms", str(case["live"][1])]
    return ["--steps", str(case["uses"])] if "uses" in case else []


class Stop(Exception):
    """A case cannot go on; the text says why and what to do."""


def program(a, name):
    path = os.path.join(a.programs, name + EXE)
    if not os.path.exists(path):
        raise Stop(f"{path} is missing: run `cargo build --release -p dyne-split` first")
    return path


def call(cmd, log, what):
    """Runs a command with its output in `log`; on failure the last lines go into the reason."""
    with open(log, "a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        # (Python writes to a file in the PC's own code page, and not every one has the characters these tools print)
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if code != 0:
        tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-4:]
        raise Stop(f"{what} failed (status {code}): " + " / ".join(tail))


def wait_for(obs, t0, seconds, done):
    """Calls `done(events since t0)` until it returns something else than None; None when the time is up."""
    end = time.time() + seconds
    while time.time() < end:
        r = done(obs.since(t0)[0])
        if r is not None:
            return r
        time.sleep(0.1)
    return None


def newest(events, topic):
    found = [d for _, t, d in events if t == topic]
    return found[-1] if found else None


def prepare(a, obs, name, case, run):
    """The case's plan, files and messages: a list of boards, one entry per part."""
    log = os.path.join(run, "pc.log")
    out, messages = os.path.join(run, "out"), os.path.join(run, "messages")
    if "problem" in case:
        with open(os.path.join(run, "problem.toml"), "w", encoding="utf-8", newline="\n") as f:
            f.write(case["problem"])
    ids = [f"m{n}" for n in a.nodes]
    with open(os.path.join(run, "device.yaml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"networks:\n  - {{id: radio, kind: wireless, devices: [{', '.join(ids)}]}}\ndevices:\n")
        f.writelines(f"  - {{id: {i}, class: mcu}}\n" for i in ids)
    with open(os.path.join(run, "boards.txt"), "w", encoding="utf-8", newline="\n") as f:
        for n in a.nodes:
            o = obs.online[n]
            f.write(f"m{n} {o['ip']}:{o.get('udp_port', a.udp_port)}\n")
        f.write(f"global {a.pc_ip}:{a.pc_port}\n")
    if "motion" in case:
        call([program(a, "dyne-split-boards"), "--motion", case["motion"], os.path.join(run, "device.yaml"),
              os.path.join(run, "boards.txt"), messages], log, "dyne-split-boards --motion")
    elif "untrained" in case:
        call([program(a, "dyne-split-boards"), "--untrained", case["untrained"], os.path.join(run, "device.yaml"), out],
             log, "dyne-split-boards --untrained")
    else:
        call([program(a, "dyne"), "partition", os.path.join(run, "problem.toml"), "--devices",
              os.path.join(run, "device.yaml"), "-o", out] + case.get("options", []), log, "dyne partition")
    if "motion" not in case:
        call([program(a, "dyne-split-boards"), out, "--addresses", os.path.join(run, "boards.txt"), "-o", messages]
             + uses_options(case),
             log, "dyne-split-boards")
    boards = []
    for e in json.load(open(os.path.join(messages, "expected.json"), encoding="utf-8")):
        # a physics problem's files are the plan's; a model's contain its input and are beside the messages
        file = next(p for p in (os.path.join(d, e["file"]) for d in (messages, out)) if os.path.exists(p))
        message = json.load(open(os.path.join(messages, f"part-{e['part']:04d}.json"), encoding="utf-8"))
        # about ten reports of the times per run: a board sends about one message per second
        # (and a whole number of steps in each, where a step has several calls)
        per = case.get("calls", 5 if name == "room" else 1)
        calls = message["cluster"]["steps"] * per
        message["mode"].update(case.get("mode", {}), rt_every=max(per, calls // 10 // per * per))
        boards.append(dict(part=e["part"], node=int(e["device"][1:]), file=file, want=e["crc32"], message=message, instructions=e.get("instructions")))
    return boards


def run_case(a, obs, name, case, run):
    """Runs one case; its entry of the results."""
    os.makedirs(run)
    boards = prepare(a, obs, name, case, run)
    print("  sending " + ", ".join(f"part {b['part']} ({os.path.getsize(b['file'])} bytes) to board {b['node']}"
                                     for b in boards), flush=True)

    def send(b):
        # (a job's name is its time in seconds: one per board, or they would take each other's answers)
        call([sys.executable, os.path.join(HERE, "dyne_ota.py"), "actor", "--broker", a.broker, "--mqtt-port",
              str(a.mqtt_port), "--nodes", str(b["node"]), "--wasm", b["file"], "--name", f"{name}{b['part']}",
              "--job", f"{name}-{b['node']}-{int(time.time())}", "--http-host", a.pc_ip, "--http-port",
              str(a.http_port), "--http-root", a.http_root, "--timeout", str(a.ota_timeout)],
             os.path.join(run, f"send-{b['node']}.log"), f"sending the file to board {b['node']}")
    with concurrent.futures.ThreadPoolExecutor(len(boards)) as pool:
        list(pool.map(send, boards))
    t0 = time.time()
    for b in boards:
        obs.publish(f"dyne/cfg/{b['node']}", b["message"])
    for b in boards:
        ack = wait_for(obs, t0, 15, lambda ev, b=b: newest(ev, f"dyne/cfg/{b['node']}/ack"))
        if ack is None:
            raise Stop(f"board {b['node']} did not answer its configuration within 15 s")
        if not ack.get("ok"):
            raise Stop(f"board {b['node']} refused its configuration: {ack.get('err')}")
    joined = None
    if name in ("model", "demo", "poisson") or "live" in case:
        cmd = [program(a, "dyne-split-boards"), os.path.join(run, "out"), "--addresses",
               os.path.join(run, "boards.txt"), "--join", "global"]
        cmd += uses_options(case)
        joined = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        # the boards start when this PC is ready, or the times would contain their wait for it
        line = joined.stdout.readline()
        if not line.startswith("ready"):
            raise Stop(f"this PC could not take part: {line}{joined.communicate()[0]}".strip())
    feeder = None
    try:
        if "live" in case:
            # (it sends until the run is over; the boards take what comes)
            feeder = subprocess.Popen([program(a, "dyne-split-boards"), os.path.join(run, "out"), "--addresses",
                                       os.path.join(run, "boards.txt"), "--live", "1000000", "--period-ms", str(FEED_MS),
                                       "--feed", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t1 = time.time()
        for b in boards:
            obs.publish(f"dyne/ctl/{b['node']}", {"cmd": "start"})

        def ended(ev):
            last = {b["node"]: newest(ev, f"dyne/node/{b['node']}/status") for b in boards}
            bad = [f"board {n}: {d.get('err', d['state'])}" for n, d in last.items()
                   if d and d["state"] in ("err", "offline")]
            if bad:
                raise Stop("; ".join(bad))
            return last if all(d and d["state"] == "done" for d in last.values()) else None
        last = wait_for(obs, t1, a.timeout, ended)
        if last is None:
            states = {b["node"]: obs.status.get(b["node"], {}) for b in boards}
            raise Stop(f"not done within {a.timeout} s; last states: "
                       + "; ".join(f"board {n}: {d.get('state')}"
                                   + (f", waiting in step {d['step']} for links {d['missing']}" if d.get("stall") else "")
                                   for n, d in states.items()))
        seconds = time.time() - t1
        said = joined.communicate(timeout=70)[0].strip() if joined else None
        if joined and joined.returncode != 0:
            raise Stop(f"this PC could not take part: {said}")
    except Stop:
        for b in boards:
            obs.publish(f"dyne/ctl/{b['node']}", {"cmd": "stop"})
        raise
    finally:
        for p in (joined, feeder):
            if p and p.poll() is None:
                p.kill()
                p.wait()
    time.sleep(1.0)  # the last reports of the times
    live = replay(a, obs, case, run, boards, last, t1) if "live" in case else None
    events = obs.since(t1)[0]
    rows = []
    for b in boards:
        got = last[b["node"]]
        # (the first report contains the wait until every board has started)
        rt = [d for _, t, d in events if t == f"dyne/node/{b['part']}/rt"][1:]
        calls = sum(d["window"] for d in rt)
        mean = (lambda k: round(sum(d[k]["mean"] * d["window"] for d in rt) / calls, 3)) if calls else (lambda k: None)
        step, compute = mean("step_ms"), mean("compute_ms")
        rows.append(dict(part=b["part"], board=b["node"], expected=b["want"], reported=got["crc32"],
                         equal=live is not None or got["crc32"] == b["want"], calls_timed=calls, compute_ms=compute,
                         exchange_ms=None if step is None else round(step - compute, 3), call_ms=step,
                         sent=got.get("sent"), resent=got.get("resend"), dropped=got.get("test_dropped"),
                         came_within=got.get("came_within")))
    if live:
        rows = [dict(r, **got) for r, got in zip(rows, live["boards"])]
    timed = [r for r in rows if r["call_ms"] is not None]
    result = dict(case=name, ok=all(r["equal"] for r in rows), seconds=round(seconds, 1), boards=rows, joined=said)
    if live:
        result["replay"], result["uses"] = live["said"], case["live"][0]
    if "calls" in case and timed:
        result["calls_per_use"] = case["calls"]
        result["use_ms"] = round(case["calls"] * max(r["call_ms"] for r in timed), 1)
        result["use_compute_ms"] = round(case["calls"] * max(r["compute_ms"] for r in timed), 1)
        counted = [(case["calls"] * r["compute_ms"] * 1e6 / b["instructions"]) for r, b in zip(rows, boards)
                   if b["instructions"] and r["compute_ms"] is not None]
        if counted:
            result["ns_per_instruction"] = round(max(counted))
    return result


def replay(a, obs, case, run, boards, last, t1):
    """What the boards recorded at every use, computed again on this PC; a use with other bits, or no record, is a Stop."""
    uses = case["live"][0]
    topics = {f"dyne/node/{b['part']}/use" for b in boards}
    expected = len(boards) * uses - sum(last[b["node"]].get("input", {}).get("log_skip", 0) for b in boards)

    def all_here(ev):
        found = [(t, d) for _, t, d in ev if t in topics]
        return found if len(found) >= expected else None
    wait_for(obs, t1, 10, all_here)
    records = [(t, d) for _, t, d in obs.since(t1)[0] if t in topics]
    path = os.path.join(run, "records.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{t} {json.dumps(d)}\n" for t, d in records)
    p = subprocess.run([program(a, "dyne-split-boards"), os.path.join(run, "out"), "--replay", path],
                       capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0:
        raise Stop(f"the recorded uses ({len(records)} records): {(p.stdout + p.stderr).strip()}")
    got = [dict(input=last[b["node"]].get("input", {}), recorded=sum(t == f"dyne/node/{b['part']}/use" for t, _ in records))
           for b in boards]
    return dict(said=p.stdout.strip(), boards=got)


def markdown(a, results, commit):
    lines = ["## Parts of a split plan on real boards" if not a.rehearsal else "## Rehearsal on a PC, no board took part", "",
             f"Commit `{commit}`, {len(a.nodes)} boards ({', '.join(map(str, a.nodes))}), {time.strftime('%Y-%m-%d %H:%M')}.", "",
             "| case | part | board | checksum as expected | compute per call (ms) | exchange per call (ms) | sent again |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for r in results:
        if r.get("error"):
            lines.append(f"| {r['case']} | - | - | **NOT RUN** | | | |")
        for b in r.get("boards", []):
            lines.append(f"| {r['case']} | {b['part']} | {b['board']} | "
                         + ("yes, every recorded use" if "replay" in r else "yes" if b["equal"] else f"**NO**: {b['reported']}, expected {b['expected']}")
                         + " | " + " | ".join("-" if b[k] is None else str(b[k]) for k in ("compute_ms", "exchange_ms", "resent")) + " |")
    lines.append("")
    for r in results:
        if r.get("error"):
            lines.append(f"- **{r['case']}**: {r['error']}")
        elif r.get("use_ms") is not None:
            what = {"model": "use of the model", "demo": "use of the model", "live": "use of the model",
                    "livefast": "use of the model", "poisson": "iteration"}.get(r["case"], "step of the prediction")
            lines.append(f"- **{r['case']}**: one {what} took {r['use_ms']} ms on the slowest board "
                         f"({r['calls_per_use']} calls), {r['use_compute_ms']} ms of it computation"
                         + (f", {r['ns_per_instruction']} ns per WebAssembly instruction." if "ns_per_instruction" in r else "."))
        if "replay" in r:
            lines.append(f"  - of {r['uses']} uses: {r['replay']}.")
            lines += [f"  - board {b['board']}: {b['input'].get('msgs')} messages with new values, oldest value used "
                      f"{b['input'].get('oldest_ms')} ms old, {b['recorded']} uses recorded, {b['input'].get('log_skip')} records not sent"
                      for b in r["boards"]]
            if r["case"] == "live":
                lines.append("  - the time of a use is without the wait for its turn every 200 ms, but with the wait for a board whose turn comes later.")
    came = [(r["case"], b["came_within"]) for r in results for b in r.get("boards", []) if r["case"] == "motion" and b.get("came_within")]
    if came:
        total = {k: sum(c[k] for _, c in came) for k in ("10", "20", "30", "50", "all")}
        lines += ["- **motion**: of " + str(total["all"]) + " neighbours' messages, "
                  + ", ".join(f"{100 * total[k] / total['all']:.1f} % had come within {k} ms" for k in ("10", "20", "30", "50"))
                  + " after the board began to send its own of the same step."]
    lines += ["", "The times are means over the run without its first tenth, as the boards report them. Written by scripts/hwday_parts.py.", ""]
    return "\n".join(lines)


def open_ports(a):
    """This PC's two ports: one server with every board's files for the whole run, and the port of `model`, `demo` and
    `poisson`. One that is refused is replaced by a free one. Returns the server."""
    def replaced(what, option, old, new):
        print(f"port {old} for {what} is in use by another program, or Windows has reserved it: using port {new} instead "
              f"(to choose one yourself: {option})", flush=True)
    a.http_root = tempfile.mkdtemp(prefix="dyne_files_")
    server = start_http(a.http_root, "127.0.0.1" if a.pc_ip == "127.0.0.1" else "0.0.0.0", a.http_port)
    if a.http_port not in (0, server.server_port):
        replaced("the boards' files", "--http-port", a.http_port, server.server_port)
    a.http_port = server.server_port
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.bind(("0.0.0.0", a.pc_port))
        except OSError:
            s.bind(("0.0.0.0", 0))
            replaced("the values this PC exchanges with the boards", "--pc-port", a.pc_port, s.getsockname()[1])
            a.pc_port = s.getsockname()[1]
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--practice", action="store_true", help="three pretended boards on this PC, and nothing else needed")
    ap.add_argument("--broker", help="address of the MQTT broker (this PC, as the boards see it)")
    ap.add_argument("--nodes", help="node ids of the boards, for example 11,12,13 (2 to 4)")
    ap.add_argument("--only", help="some of " + ",".join([*CASES, *LIVE]))
    ap.add_argument("--live", action="store_true", help="new made-up input at every use (issue #618): " + ",".join(LIVE))
    ap.add_argument("--check", action="store_true", help="look whether everything is ready, and run nothing")
    ap.add_argument("--timeout", type=float, default=300.0, help="longest wait for one run (s)")
    ap.add_argument("--ota-timeout", type=float, default=120.0, help="longest wait for sending one file (s)")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--udp-port", type=int, default=7777, help="the boards' data port (menuconfig)")
    ap.add_argument("--pc-ip", help="this PC's address as the boards see it (default: found from the broker's)")
    ap.add_argument("--pc-port", type=int, default=42100, help="this PC's UDP port for model, demo and poisson")
    ap.add_argument("--http-port", type=int, default=8070, help="this PC's port the boards fetch their files from")
    ap.add_argument("--programs", default=os.path.join(ROOT, "target", "release"), help="where dyne is")
    ap.add_argument("--out", help="directory of the results (default hwday_out/<time>_parts)")
    ap.add_argument("--rehearsal", action="store_true", help=argparse.SUPPRESS)  # scripts/tests/check_hwday_parts.py
    a = ap.parse_args()
    every = {**CASES, **LIVE}
    names = a.only.split(",") if a.only else list(LIVE if a.live else CASES)
    broker = None
    if a.practice and any(n in LIVE for n in names):
        ap.error("--live has no practice: the pretended boards do not run the firmware's code")
    if a.practice:
        from hwday_fake_boards import Board
        broker = dyne_mqtt_lite.Broker("127.0.0.1", 0)
        a.broker, a.nodes, a.pc_ip, a.rehearsal, a.mqtt_port = "127.0.0.1", "11,12,13", "127.0.0.1", True, broker.start()
        Board.command = staticmethod(lambda *run: [os.path.join(a.programs, "dyne-split-boards" + EXE), "--as-board", *run])
        Board.work = tempfile.mkdtemp(prefix="dyne_practice_")
        fake = argparse.Namespace(broker=a.broker, port=a.mqtt_port, die={}, seed=1)
        boards = [Board(n, fake, dyne_mqtt_lite) for n in (11, 12, 13)]
        print(f"PRACTICE: {len(boards)} pretended boards on this PC, no real one takes part")
    elif not a.broker or not a.nodes:
        ap.error("--broker and --nodes are needed (or --practice)")
    a.nodes = [int(n) for n in a.nodes.split(",")]
    if not 2 <= len(a.nodes) <= 4 or len(set(a.nodes)) != len(a.nodes) or any(n not in every for n in names):
        ap.error("--nodes takes 2 to 4 different ids, and --only names from " + ",".join(every))
    a.pc_ip = a.pc_ip or guess_host(a.broker)
    obs = Observer(dyne_mqtt_lite.pick("auto"), a.broker, a.mqtt_port)
    server = None
    try:
        for p in ("dyne", "dyne-split-boards"):
            program(a, p)
        wait_for(obs, 0, 5, lambda _: True if all(n in obs.status for n in a.nodes) else None)
        # a board's last message says how its last run ended, and only the one after a start has its address
        silent = [n for n in a.nodes if n not in obs.online and obs.status.get(n, {}).get("state", "offline") != "offline"]
        if silent:
            print(f"restarting boards {silent} to learn their addresses", flush=True)
            for n in silent:
                obs.publish(f"dyne/ctl/{n}", {"cmd": "reboot"})
            wait_for(obs, 0, 60, lambda _: True if all(n in obs.online for n in silent) else None)
        missing = [n for n in a.nodes if n not in obs.online or obs.status[n].get("state") == "offline"]
        if missing:
            raise Stop(f"boards {missing} are not online (seen: {sorted(obs.status)}): is their power on, and the broker's "
                       "address the one in sdkconfig.local?")
        server = open_ports(a)
        print(f"ready: boards {a.nodes} are online, this PC is {a.pc_ip}")
        if a.check:
            return 0
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        out = a.out or os.path.join(ROOT, "hwday_out", time.strftime("%Y%m%d-%H%M%S") + "_parts")
        os.makedirs(out)
        results = []
        for k, name in enumerate(names):
            print(f"[{k + 1}/{len(names)}] {name}", flush=True)
            try:
                r = run_case(a, obs, name, every[name], os.path.join(out, name))
            except Stop as e:
                r = dict(case=name, ok=False, error=str(e))
            print(f"  {'PASS' if r['ok'] else 'FAIL'}" + (f": {r['error']}" if r.get("error") else f" ({r['seconds']} s)"), flush=True)
            results.append(r)
            # written after every case, so that a run that is interrupted leaves what it has
            with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
                json.dump(dict(commit=commit, rehearsal=a.rehearsal, results=results), f, indent=1)
            with open(os.path.join(out, "results.md"), "w", encoding="utf-8", newline="\n") as f:
                f.write(markdown(a, results, commit))
        good = sum(r["ok"] for r in results)
        where = os.path.join(out, "results.md")
        print(f"{good} of {len(results)} cases PASS. " + (f"This was practice; the results are in {where}" if a.practice
                                                       else f"Paste this file into issue #{618 if names[0] in LIVE else 581}: {where}"))
        return 0 if good == len(results) else 1
    except Stop as e:
        print(f"NOT READY: {e}")
        return 2
    finally:
        obs.close()
        if server:
            server.shutdown()
            server.server_close()
            shutil.rmtree(a.http_root, ignore_errors=True)
        if broker:
            broker.stop()
            shutil.rmtree(Board.work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
