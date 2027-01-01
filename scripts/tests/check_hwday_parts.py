#!/usr/bin/env python3
"""The hardware day's command (scripts/hwday_parts.py, issue #581) rehearsed on a PC.

Three fake boards answer over MQTT as scripts/wave2d_fake_nodes.py's do. What they run is the firmware's own C code: the program `board` of
node-esp32/host_run, with the file they were sent and the message they got. All cases must pass, and a board that
reports another checksum, one that is switched off and one that refuses must be told apart.

  python scripts/tests/check_hwday_parts.py BOARD_PROGRAM PROGRAMS_DIR OUT_DIR
Written by an AI assistant (Claude Code), 2027-01-01.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.request

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCRIPTS)
import dyne_mqtt_lite  # noqa: E402
from wave2d_fake_nodes import FakeNode  # noqa: E402


class Board(FakeNode):
    """A fake board whose run is the firmware's C code in a process of its own."""
    program = work = None
    wrong = refuses = False

    def ota_actor(self, d):
        self.file = os.path.join(self.work, f"{self.nid}.wasm")
        with open(self.file, "wb") as f:
            f.write(urllib.request.urlopen(d["wasm"]["url"], timeout=15).read())
        super().ota_actor(d)

    def on_cfg(self, payload):
        d = json.loads(payload)
        self.cfg, self.message = {"idx": d["node"]["idx"]}, payload
        ack = {"ok": not self.refuses, "idx": self.cfg["idx"], "gen": d["gen"]}
        self.pub(f"cfg/{self.nid}/ack", dict(ack, err="this board holds part 9") if self.refuses else ack, qos=1)

    def run_bsp(self):
        self.udp.close()
        path = os.path.join(self.work, f"{self.nid}.json")
        with open(path, "wb") as f:
            f.write(self.message)
        p = subprocess.Popen([self.program, self.file, path, str(self.udp_port)], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True)
        for line in p.stdout:
            topic, text = line.split(" ", 1)
            d = json.loads(text)
            if topic == "status":
                state = d.pop("state")
                if state == "done" and self.wrong:
                    d["crc32"] = "0x00000000"
                self.pub_status({"error": "err"}.get(state, state), **d)
            elif topic.endswith("/rt"):
                self.pub(topic, d)


def free_port(kind):
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    program, programs, out = sys.argv[1:]
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    Board.program, Board.work = os.path.abspath(program), out
    broker = dyne_mqtt_lite.Broker("127.0.0.1", 0)
    port = broker.start()
    args = argparse.Namespace(broker="127.0.0.1", port=port, die={}, seed=1)
    boards = [Board(n, args, dyne_mqtt_lite) for n in (11, 12, 13)]
    n = 0

    def day(*more):
        nonlocal n
        n += 1
        cmd = [sys.executable, os.path.join(SCRIPTS, "hwday_parts.py"), "--broker", "127.0.0.1", "--mqtt-port", str(port),
               "--nodes", "11,12,13", "--pc-ip", "127.0.0.1", "--pc-port", str(free_port(socket.SOCK_DGRAM)),
               "--http-port", str(free_port(socket.SOCK_STREAM)), "--programs", programs, "--timeout", "60",
               "--rehearsal", "--out", os.path.join(out, str(n)), *more]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout + r.stderr, flush=True)
        return r.returncode, r.stdout

    def need(ok, what):
        if not ok:
            raise SystemExit(f"FAIL: {what}")

    need(day("--check")[0] == 0, "the boards are ready")
    code, text = day()
    need(code == 0 and "6 of 6 cases PASS" in text, "every case passes")
    results = json.load(open(os.path.join(out, "2", "results.json"), encoding="utf-8"))["results"]
    need(all(b["compute_ms"] is not None and b["calls_timed"] > 0 for r in results for b in r["boards"]), "every board's times")
    need(all(b["dropped"] > 0 for r in results if r["case"] == "loss" for b in r["boards"]), "datagrams were dropped")
    need(all(b["resent"] < 50 for r in results if r["case"] != "loss" for b in r["boards"]), "no board waits for the PC to join")
    text = open(os.path.join(out, "2", "results.md"), encoding="utf-8").read()
    need("Rehearsal on a PC" in text and "one use of the model took" in text, "the text for the issue")
    boards[1].wrong = True
    code, said = day("--only", "heat")
    text = open(os.path.join(out, "3", "results.md"), encoding="utf-8").read()
    need("restarting boards [11, 12, 13]" in said, "the addresses after an earlier run")
    need(code == 1 and "**NO**: 0x00000000" in text, "a wrong checksum is a failure")
    boards[1].wrong, boards[1].refuses = False, True
    code, text = day("--only", "heat")
    need(code == 1 and "board 12 refused its configuration: this board holds part 9" in text, "a refusal")
    boards[1].cl.publish("dyne/node/12/status", json.dumps({"state": "offline"}), qos=1, retain=True)
    code, text = day("--only", "heat")
    need(code == 2 and "boards [12] are not online" in text, "a board that is off")
    broker.stop()
    print("6 cases on 3 fake boards that run the firmware's C code; a wrong checksum, a refusal and a board that is off are found")


if __name__ == "__main__":
    main()
