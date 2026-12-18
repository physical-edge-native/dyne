#!/usr/bin/env python3
"""One command per state of the hardware day's energy measurement (issue #467, for #247): drive the board, take the
multimeter readings by hand, write them to a file; then compute the energies.

Design record: docs/design/2026-12-11-esp32-energy-multimeter.md. One ESP32-DevKitC-VE, a multimeter in series with
the 5 V line of an opened USB cable (the maintainer's choice in #247). The meter reads averages only, so each state is
held while 12 readings are typed in, one every 5 s, after 10 s of settling.

  python scripts/hwday_energy.py state S0    --run RUN --broker PC_IP --node ID
  python scripts/hwday_energy.py state S1a   --run RUN --broker PC_IP --node ID --pc-ip PC_IP   (256 B at 200/s)
  python scripts/hwday_energy.py state S1b   --run RUN --broker PC_IP --node ID --pc-ip PC_IP   (1024 B at 50/s)
  python scripts/hwday_energy.py state S2    --run RUN --broker PC_IP --node ID                 (computing)
  python scripts/hwday_energy.py state S3    --run RUN --broker PC_IP --node ID                 (computing, radio off)
  python scripts/hwday_energy.py state S0off --run RUN --broker PC_IP --node ID                 (idle, radio off)
  python scripts/hwday_energy.py summarise RUN [--acc-pct 1.0 --acc-digits 3] [--instr-per-step N]

The states:
  S0     idle: connected to the access point, power saving off, nothing running
  S1a/b  sending: energy_send (node-esp32, #311), the same bytes per second at two message sizes
  S2     computing: a one-device run of a 1x1 split plan (dyne-split-plan --split rect:1x1, the wave solver on 41x41,
         no step pacing) through wave2d_cluster.py; its steps per second come from the board's field2d reports, which
         this tool records; the run is stopped after the readings
  S3     S2 with the radio off: the same run, and energy_radio (#466) switches Wi-Fi off for the readings; the steps
         per second come from the board's report when the radio is back
  S0off  idle with the radio off (energy_radio without a run): the baseline for S3 (hypothesis H3)
Each `state` command appends one line to RUN/readings.jsonl: the readings [mA], the meter's range and resolution,
the supply voltage (typed in after the state, in a separate pass with the meter as a voltmeter, or assumed 5 V), and
what the board reported. Repeat each state three times in a shuffled order (the design record); every line counts.
With --readings-file the readings come from a file (one number per line) instead of the keyboard, and with --dry-run
the command only prints what it would do.

`summarise` (design record, "What the result is"): per state the mean current over all its readings, then
  E_msg = V (I_S1 - I_S0) / messages per second, E_bit = E_msg / bits, E_msg = a + b * bits from S1a and S1b,
  E_step = V (I_S2 - I_S0) / steps per second, E_step(radio off) = V (I_S3 - I_S0off) / steps per second,
  E_instr = E_step / instructions per step (with --instr-per-step), and the two ratios.
Uncertainty of a state's current: the standard error of its readings and the meter's stated accuracy
(+-(acc-pct % of the reading + acc-digits counts of the resolution), taken as a uniform bound, / sqrt(3)), added in
quadrature; a difference adds both states' uncertainties in quadrature; the voltage adds its own (0.25 V when assumed,
the USB range 4.75-5.25 V). A difference under three resolutions is reported as an upper bound, not as a value.
Writes RUN/results.json and RUN/results.md. Standard library only (paho-mqtt is used when installed, otherwise
scripts/dyne_mqtt_lite.py). Written by an AI assistant (Claude Code), 2026-12-18.
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXE = ".exe" if os.name == "nt" else ""

STATES = {
    "S0": "idle, radio on",
    "S1a": "sending 256 B at 200 per second",
    "S1b": "sending 1024 B at 50 per second",
    "S2": "computing (wave 41x41, one device), radio on",
    "S3": "computing, radio off",
    "S0off": "idle, radio off",
}
SEND = {"S1a": (256, 200), "S1b": (1024, 50)}
ASSUMED_V, ASSUMED_U_V = 5.0, 0.25


# ---------------------------------------------------------------- the board, over MQTT

def mqtt_client():
    try:
        import paho.mqtt.client as mqtt  # noqa: F401
    except ImportError:
        sys.path.insert(0, HERE)
        import dyne_mqtt_lite as mqtt
    return mqtt


class Board:
    """Publishes ctl commands to one node and records its energy reports and field2d steps with their times."""

    def __init__(self, broker, port, node):
        mqtt = mqtt_client()
        self.node = node
        self.lock = threading.Lock()
        self.energy, self.steps = [], []
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"hwday-energy-{os.getpid()}")
        self.c.on_message = self._on
        self.c.connect(broker, port, 60)
        self.c.loop_start()
        self.c.subscribe(f"dyne/node/{node}/energy", 1)
        self.c.subscribe("dyne/node/+/field2d", 0)
        time.sleep(0.5)

    def _on(self, _c, _u, m):
        try:
            d = json.loads(m.payload.decode("utf-8"))
        except ValueError:
            return
        t = time.time()
        with self.lock:
            if m.topic.endswith("/energy"):
                self.energy.append((t, d))
            elif m.topic.endswith("/field2d") and "step" in d:
                self.steps.append((t, int(d["step"])))

    def ctl(self, cmd):
        self.c.publish(f"dyne/ctl/{self.node}", json.dumps(cmd), qos=1).wait_for_publish(5)

    def wait_energy(self, pred, timeout):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                for _, d in self.energy:
                    if pred(d):
                        return d
            time.sleep(0.2)
        return None

    def close(self):
        self.c.loop_stop()
        self.c.disconnect()


# ---------------------------------------------------------------- readings

def take_readings(a, source):
    """Settle, then one reading every `every` seconds: from the keyboard, or from the readings file."""
    out = []
    print(f"settling {a.settle} s ...", flush=True)
    if source is None:
        time.sleep(a.settle)
    for k in range(a.readings):
        if source is not None:
            v = source.pop(0)
        else:
            if k:
                time.sleep(max(0.0, a.every - 1.0))
            while True:
                s = input(f"  reading {k + 1}/{a.readings} [mA]: ").strip()
                try:
                    v = float(s)
                    break
                except ValueError:
                    print("  a number in mA, please")
        out.append((time.time(), v))
    return out


def ask(prompt, given, cast, default=None):
    if given is not None:
        return given
    s = input(prompt).strip()
    if not s:
        return default
    return cast(s)


# ---------------------------------------------------------------- one state

def rep_of(run, state):
    path = os.path.join(run, "readings.jsonl")
    if not os.path.exists(path):
        return 1
    with open(path, encoding="utf-8") as f:
        return 1 + sum(1 for line in f if json.loads(line).get("state") == state)


def compute_plan(a):
    plan = os.path.join(a.run, "compute_plan")
    return plan, [os.path.join(ROOT, "target", "release", "dyne-split-plan" + EXE), "--out", plan, "--split", "rect:1x1",
                  "--grid", "41x41", "--steps", str(a.steps), "--model", "wave"]


def cluster_cmd(a, plan, out):
    return [sys.executable or "python3", os.path.join(HERE, "wave2d_cluster.py"), "run", "--broker", a.broker,
            "--configs", plan, "--nodes", str(a.node), "--field-every", str(a.field_every), "--rt-every", "0",
            "--timeout", "36000", "--out", out]


def cmd_state(a):
    st = a.name
    if st not in STATES:
        sys.exit(f"unknown state {st}: one of {', '.join(STATES)}")
    hold = a.settle + a.readings * a.every + 10
    rep = rep_of(a.run, st)
    print(f"state {st} ({STATES[st]}), repetition {rep}, about {hold} s; board {a.node}")
    plan, plan_cmd = compute_plan(a)
    run_out = os.path.join(a.run, f"{st}_rep{rep}_run")
    steps = []
    if st in SEND:
        b, r = SEND[st]
        steps.append(("send", {"cmd": "energy_send", "bytes": b, "rate": r, "seconds": hold, "dst": a.pc_ip or "?",
                               "port": a.udp_port}))
    if st in ("S2", "S3"):
        steps.append(("plan", plan_cmd))
        steps.append(("run", cluster_cmd(a, plan, run_out)))
    if st in ("S3", "S0off"):
        steps.append(("radio", {"cmd": "energy_radio", "off_s": int(math.ceil(a.settle + a.readings * a.every + 5))}))
    if st in ("S2", "S3"):
        steps.append(("stop", {"cmd": "stop"}))
    if a.dry_run:
        for k, v in steps:
            print(f"  {k}: {' '.join(v) if isinstance(v, list) else json.dumps(v)}")
        print(f"  then {a.readings} readings, one every {a.every} s, appended to {os.path.join(a.run, 'readings.jsonl')}")
        return 0
    if st in SEND and not a.pc_ip:
        sys.exit("--pc-ip: the address the board sends to (this PC)")
    os.makedirs(a.run, exist_ok=True)
    source = None
    if a.readings_file:
        with open(a.readings_file, encoding="utf-8") as f:
            source = [float(x) for x in f.read().split()]
    board = Board(a.broker, a.mqtt_port, a.node)
    proc = None
    report = {}
    try:
        if st in ("S2", "S3"):
            if subprocess.call(plan_cmd) != 0:
                sys.exit("dyne-split-plan failed (build it: cargo build --release -p dyne-split --bin dyne-split-plan)")
            proc = subprocess.Popen(cluster_cmd(a, plan, run_out))
            print("waiting for the run to start (field2d reports) ...", flush=True)
            t_end = time.time() + 120
            while time.time() < t_end and len(board.steps) < 2:
                time.sleep(0.5)
            if len(board.steps) < 2:
                sys.exit("no field2d report in 2 minutes: is the run going? (see the wave2d_cluster.py output)")
        for k, v in steps:
            if k in ("send", "radio"):
                board.ctl(v)
        readings = take_readings(a, source)
        if st in SEND:
            d = board.wait_energy(lambda d: "sent" in d, hold + 30)
            report = {"energy_send": d}
        if st in ("S3", "S0off"):
            d = board.wait_energy(lambda d: d.get("radio") == "back", 120)
            report = {"energy_radio": d}
        if st == "S2":
            t0, t1 = readings[0][0] - a.every, readings[-1][0]
            pts = [p for p in board.steps if t0 <= p[0] <= t1] or board.steps
            report = {"field2d": pts}
    finally:
        if proc is not None:
            board.ctl({"cmd": "stop"})
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                proc.terminate()
        board.close()
    rng = ask("meter range used (e.g. 200mA): ", a.range, str, "")
    res = ask("meter resolution on that range [mA] (e.g. 0.1): ", a.resolution_ma, float, None)
    volt = ask("supply voltage at the board [V] (empty = assumed 5.0): ", a.voltage, float, None)
    line = {"state": st, "rep": rep, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "readings_mA": [v for _, v in readings],
            "range": rng, "resolution_mA": res, "voltage_V": volt, "board": report}
    with open(os.path.join(a.run, "readings.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print(f"recorded: {st} rep {rep}, mean {statistics.mean(line['readings_mA']):.3f} mA over {len(readings)} readings")
    return 0


# ---------------------------------------------------------------- summarise

def load_lines(run):
    with open(os.path.join(run, "readings.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def current(lines, acc_pct, acc_digits):
    """(mean mA, uncertainty mA, resolution mA, n) of a state over all its readings."""
    vals = [v for line in lines for v in line["readings_mA"]]
    res = max((line.get("resolution_mA") or 0.0) for line in lines)
    mean = statistics.mean(vals)
    sem = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    meter = (acc_pct / 100.0 * abs(mean) + acc_digits * res) / math.sqrt(3)
    return mean, math.hypot(sem, meter), res, len(vals)


def voltage(lines):
    vs = [line["voltage_V"] for line in lines if line.get("voltage_V") is not None]
    if not vs:
        return ASSUMED_V, ASSUMED_U_V, True
    u = statistics.stdev(vs) / math.sqrt(len(vs)) if len(vs) > 1 else 0.01
    return statistics.mean(vs), max(u, 0.01), False


def rate(state, lines):
    """Actions per second in this state: messages (S1), steps (S2, S3)."""
    rs = []
    for line in lines:
        b = line.get("board") or {}
        if state in SEND and b.get("energy_send"):
            d = b["energy_send"]
            rs.append(d["sent"] / (d["elapsed_ms"] / 1000.0))
        elif state == "S2" and b.get("field2d"):
            p = b["field2d"]
            if len(p) >= 2 and p[-1][0] > p[0][0]:
                rs.append((p[-1][1] - p[0][1]) / (p[-1][0] - p[0][0]))
        elif state == "S3" and b.get("energy_radio"):
            d = b["energy_radio"]
            if d.get("running") and d.get("step_on", -1) >= 0 and d.get("off_ms"):
                rs.append((d["step_on"] - d["step_off"]) / (d["off_ms"] / 1000.0))
    return statistics.mean(rs) if rs else None


def energy(name, hi, lo, v, rate_per_s, per):
    """V (I_hi - I_lo) / rate, with its uncertainty; an upper bound when the difference is under three resolutions."""
    d = hi[0] - lo[0]
    u_d = math.hypot(hi[1], lo[1])
    res = max(hi[2], lo[2])
    if rate_per_s is None:
        return {"name": name, "per": per, "value_J": None, "note": "no rate reported"}
    if res and d < 3 * res:
        return {"name": name, "per": per, "upper_bound_J": v[0] * 3 * res * 1e-3 / rate_per_s, "difference_mA": d,
                "note": "difference under three resolutions: upper bound"}
    e = v[0] * d * 1e-3 / rate_per_s
    u = abs(e) * math.hypot(v[1] / v[0], u_d / d if d else 0.0)
    return {"name": name, "per": per, "value_J": e, "u_J": u, "difference_mA": d, "u_difference_mA": u_d,
            "rate_per_s": rate_per_s}


def summarise(run, acc_pct, acc_digits, instr_per_step):
    lines = load_lines(run)
    by = {}
    for line in lines:
        by.setdefault(line["state"], []).append(line)
    v = voltage(lines)
    states = {}
    for st, ls in sorted(by.items()):
        m, u, res, n = current(ls, acc_pct, acc_digits)
        states[st] = {"mean_mA": m, "u_mA": u, "resolution_mA": res, "readings": n, "repetitions": len(ls),
                      "rate_per_s": rate(st, ls)}
    cur = {st: (s["mean_mA"], s["u_mA"], s["resolution_mA"]) for st, s in states.items()}
    out = {"voltage_V": v[0], "u_voltage_V": v[1], "voltage_assumed": v[2], "acc_pct": acc_pct, "acc_digits": acc_digits,
           "states": states, "energies": []}
    msg = {}
    if "S0" in cur:
        for st, (b, _) in SEND.items():
            if st in cur:
                e = energy(f"E_msg ({st}, {b} B)", cur[st], cur["S0"], v, states[st]["rate_per_s"], "message")
                out["energies"].append(e)
                if e.get("value_J") is not None:
                    msg[st] = e
                    out["energies"].append({"name": f"E_bit ({st}, {b} B)", "per": "bit", "value_J": e["value_J"] / (8 * b),
                                            "u_J": e["u_J"] / (8 * b)})
        if "S2" in cur:
            out["energies"].append(energy("E_step (S2)", cur["S2"], cur["S0"], v, states["S2"]["rate_per_s"], "step"))
    if "S0off" in cur and "S3" in cur:
        out["energies"].append(energy("E_step, radio off (S3)", cur["S3"], cur["S0off"], v, states["S3"]["rate_per_s"], "step"))
    if len(msg) == 2:
        ea, eb = msg["S1a"], msg["S1b"]
        ba, bb = 8 * SEND["S1a"][0], 8 * SEND["S1b"][0]
        slope = (eb["value_J"] - ea["value_J"]) / (bb - ba)
        u_slope = math.hypot(ea["u_J"], eb["u_J"]) / abs(bb - ba)
        icpt = ea["value_J"] - slope * ba
        u_icpt = math.hypot(ea["u_J"], ba * u_slope)
        out["energies"].append({"name": "b (energy per bit sent, from E_msg = a + b bits)", "per": "bit", "value_J": slope, "u_J": u_slope})
        out["energies"].append({"name": "a (energy per message, from E_msg = a + b bits)", "per": "message", "value_J": icpt, "u_J": u_icpt,
                                "note": "the two messages' uncertainties are treated as independent"})
    step = next((e for e in out["energies"] if e["name"] == "E_step (S2)" and e.get("value_J") is not None), None)
    bit = next((e for e in out["energies"] if e["name"].startswith("b (") and e["value_J"] > 0), None)
    if step and instr_per_step:
        out["energies"].append({"name": "E_instr", "per": "WebAssembly instruction", "value_J": step["value_J"] / instr_per_step,
                                "u_J": step["u_J"] / instr_per_step, "note": f"{instr_per_step} instructions per step (given)"})
    if step and bit:
        r = step["value_J"] / bit["value_J"]
        out["ratios"] = {"bits_per_step": r, "u_bits_per_step": abs(r) * math.hypot(step["u_J"] / step["value_J"], bit["u_J"] / bit["value_J"])}
        if instr_per_step:
            out["ratios"]["instructions_per_bit"] = bit["value_J"] / (step["value_J"] / instr_per_step)
    return out


def fmt(e):
    if e.get("value_J") is not None:
        s = f"{e['value_J']:.4g} J per {e['per']}"
        return s + (f" +- {e['u_J']:.2g}" if "u_J" in e else "")
    if "upper_bound_J" in e:
        return f"< {e['upper_bound_J']:.4g} J per {e['per']} (upper bound)"
    return e.get("note", "-")


def markdown(s):
    out = ["# Energy per bit and per computation step (hardware day)", "",
           f"Supply voltage {s['voltage_V']:.3f} V +- {s['u_voltage_V']:.2f}" + (" (assumed)" if s["voltage_assumed"] else ""),
           f"meter accuracy +-({s['acc_pct']} % + {s['acc_digits']} counts)", "",
           "| state | what | mean current [mA] | +- | readings | repetitions | rate [1/s] |", "|---|---|---|---|---|---|---|"]
    for st, x in s["states"].items():
        r = x["rate_per_s"]
        out.append(f"| {st} | {STATES.get(st, '')} | {x['mean_mA']:.3f} | {x['u_mA']:.3f} | {x['readings']} | {x['repetitions']} | "
                   f"{'-' if r is None else f'{r:.2f}'} |")
    out += ["", "| quantity | value |", "|---|---|"]
    for e in s["energies"]:
        out.append(f"| {e['name']} | {fmt(e)} |")
    if "ratios" in s:
        r = s["ratios"]
        out.append(f"| bits that one step's energy pays for | {r['bits_per_step']:.4g} +- {r['u_bits_per_step']:.2g} |")
        if "instructions_per_bit" in r:
            out.append(f"| instructions that one bit's energy pays for | {r['instructions_per_bit']:.4g} |")
    return "\n".join(out) + "\n"


def cmd_summarise(a):
    s = summarise(a.run, a.acc_pct, a.acc_digits, a.instr_per_step)
    with open(os.path.join(a.run, "results.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    md = markdown(s)
    with open(os.path.join(a.run, "results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md, end="")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("state", help="hold one state and record the readings")
    p.add_argument("name", help=", ".join(STATES))
    p.add_argument("--run", required=True, help="the day's directory (e.g. hwday_out/energy-2026-12-23)")
    p.add_argument("--broker", required=True)
    p.add_argument("--mqtt-port", type=int, default=1883)
    p.add_argument("--node", type=int, required=True, help="the board's node id")
    p.add_argument("--pc-ip", help="where the board sends in S1a/S1b (this PC)")
    p.add_argument("--udp-port", type=int, default=9999)
    p.add_argument("--readings", type=int, default=12)
    p.add_argument("--every", type=float, default=5.0)
    p.add_argument("--settle", type=float, default=10.0)
    p.add_argument("--steps", type=int, default=20_000, help="steps of the computing run, enough for more than 3 minutes (set it from the step time measured in #340); the run is stopped after the readings")
    p.add_argument("--field-every", type=int, default=500, help="field2d report interval in steps (S2's rate)")
    p.add_argument("--range", help="meter range used (asked if not given)")
    p.add_argument("--resolution-ma", type=float, help="meter resolution on that range [mA] (asked if not given)")
    p.add_argument("--voltage", type=float, help="supply voltage at the board [V] (asked if not given)")
    p.add_argument("--readings-file", help="readings from this file instead of the keyboard (tests)")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("summarise", help="compute the energies from RUN/readings.jsonl")
    p.add_argument("run")
    p.add_argument("--acc-pct", type=float, default=1.0, help="meter accuracy: percent of the reading (its manual)")
    p.add_argument("--acc-digits", type=float, default=3.0, help="meter accuracy: counts of the resolution (its manual)")
    p.add_argument("--instr-per-step", type=float, help="WebAssembly instructions per step of the computing run")
    a = ap.parse_args()
    return cmd_state(a) if a.cmd == "state" else cmd_summarise(a)


if __name__ == "__main__":
    sys.exit(main())
