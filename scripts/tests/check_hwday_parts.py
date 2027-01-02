#!/usr/bin/env python3
"""The hardware day's command (scripts/hwday_parts.py, issue #581) rehearsed on a PC.

Three fake boards (scripts/hwday_fake_boards.py) run the firmware's own C code, the program `board` of node-esp32/host_run, or with
"-" in its place `dyne-split-boards --as-board`, which every system has. All cases must pass, and a board that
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

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCRIPTS)
import dyne_mqtt_lite  # noqa: E402
from hwday_fake_boards import Board  # noqa: E402


def free_port(kind):
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    program, programs, out = sys.argv[1:]
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    exe = ".exe" if os.name == "nt" else ""
    firmware = program != "-"
    first = [os.path.abspath(program)] if firmware else [os.path.join(programs, "dyne-split-boards" + exe), "--as-board"]
    Board.command, Board.work = staticmethod(lambda *run: [*first, *run]), out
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
        # a PC whose code page has no Japanese characters, as CI's Windows has, on every system
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="cp1252", env=dict(os.environ, PYTHONIOENCODING="cp1252"))
        print(r.stdout + r.stderr, flush=True)
        return r.returncode, r.stdout

    def need(ok, what):
        if not ok:
            raise SystemExit(f"FAIL: {what}")

    need(day("--check")[0] == 0, "the boards are ready")
    code, text = day()
    need(code == 0 and "9 of 9 cases PASS" in text, "every case passes")
    results = json.load(open(os.path.join(out, "2", "results.json"), encoding="utf-8"))["results"]
    need(not firmware or all(b["compute_ms"] is not None and b["calls_timed"] > 0 for r in results for b in r["boards"]), "every board's times")
    need(not firmware or all(b["dropped"] > 0 for r in results if r["case"] == "loss" for b in r["boards"]), "datagrams were dropped")
    need(all(b["resent"] < 50 for r in results if r["case"] != "loss" for b in r["boards"]), "no board waits for the PC to join")
    text = open(os.path.join(out, "2", "results.md"), encoding="utf-8").read()
    need("Rehearsal on a PC" in text and (not firmware or "one use of the model took" in text and "one step of the prediction took" in text
                                                     and "neighbours' messages, " in text), "the text for the issue")
    # new input at every use (issue #618): what the boards record has the bits of this PC; without the firmware's code there is none
    code, text = day("--live")
    results = json.load(open(os.path.join(out, str(n), "results.json"), encoding="utf-8"))["results"]
    if firmware:
        need(code == 0 and "2 of 2 cases PASS" in text, "the two cases with new input pass")
        said = open(os.path.join(out, str(n), "results.md"), encoding="utf-8").read()
        need(said.count("uses have the bits of one device") == 2 and "yes, every recorded use" in said, "the text with new input")
        need(all(b["input"]["msgs"] > 0 and b["recorded"] > 100 for r in results for b in r["boards"]), "input came and was recorded")
    else:
        need(code == 1 and all("new input at every use needs a board" in r["error"] for r in results), "new input needs the firmware's code")
    # ports another program holds: the run takes others and says so
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        tcp.bind(("127.0.0.1", 0))
        tcp.listen()
        udp.bind(("0.0.0.0", 0))
        held = [str(s.getsockname()[1]) for s in (tcp, udp)]
        code, text = day("--only", "model", "--http-port", held[0], "--pc-port", held[1])
        need(code == 0 and all(f"port {p} for " in text for p in held), "ports that are in use are replaced")
        taken = subprocess.run([sys.executable, os.path.join(SCRIPTS, "dyne_mqtt_lite.py"), "broker", "--port", held[0]],
                               capture_output=True, text=True, timeout=30)
        need(taken.returncode == 1 and f"port {held[0]} cannot be used" in taken.stderr, "a second broker says so")
    boards[1].wrong = True
    code, said = day("--only", "heat")
    text = open(os.path.join(out, str(n), "results.md"), encoding="utf-8").read()
    need("restarting boards [11, 12, 13]" in said, "the addresses after an earlier run")
    need(code == 1 and "**NO**: 0x00000000" in text, "a wrong checksum is a failure")
    boards[1].wrong, boards[1].refuses = False, True
    code, text = day("--only", "heat")
    need(code == 1 and "board 12 refused its configuration: this board holds part 9" in text, "a refusal")
    boards[1].cl.publish("dyne/node/12/status", json.dumps({"state": "offline"}), qos=1, retain=True)
    code, text = day("--only", "heat")
    need(code == 2 and "boards [12] are not online" in text, "a board that is off")
    broker.stop()
    print("9 cases on 3 fake boards that run " + ("the firmware's C code" if firmware else "the parts' files without it") + "; a wrong checksum, a refusal and a board that is off are found, and ports in use replaced" + ("; new input at every use, 2 cases" if firmware else ""))


if __name__ == "__main__":
    main()
