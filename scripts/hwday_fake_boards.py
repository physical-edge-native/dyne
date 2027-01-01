#!/usr/bin/env python3
"""Fake boards for the hardware day of split parts (issue #581): for practising `scripts/hwday_parts.py` without boards.

They answer over MQTT as scripts/wave2d_fake_nodes.py's do. A run is a process of its own, with the file they were sent and
the message they got: either the firmware's C code (`board` of node-esp32/host_run, Linux and macOS) or
`dyne-split-boards --as-board` (every system; the same messages and values, not the firmware's code, and no times).

Written by an AI assistant (Claude Code), 2027-01-01.
"""
import json
import os
import subprocess
import urllib.request

from wave2d_fake_nodes import FakeNode


class Board(FakeNode):
    """`command(file, message, port)` gives the process of a run; `work` is a folder for its files."""
    command = work = None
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
        p = subprocess.Popen(type(self).command(self.file, path, str(self.udp_port)), stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8")
        ended = False
        for line in p.stdout:
            if line.startswith("{"):  # --as-board: one line at the end
                line = "status " + json.dumps(dict(json.loads(line), state="done"))
            topic, text = line.split(" ", 1)
            d = json.loads(text)
            if topic == "status":
                state = d.pop("state")
                ended |= state in ("done", "error")
                if state == "done" and self.wrong:
                    d["crc32"] = "0x00000000"
                self.pub_status({"error": "err"}.get(state, state), **d)
            elif topic.endswith("/rt"):
                self.pub(topic, d)
        if not ended:
            self.pub_status("err", err=p.stderr.read().strip()[-200:] or "the run ended without a result")
