"""wave2d_cluster.py --configs (issue #340): read dyne-split-plan's output and build each board's payload.

Usage: python scripts/tests/check_cluster_configs.py PLAN_DIR
Checks that every device's ifaces get the address of the right neighbour, that each link is seen from both ends
with the same id, that the run's generation and mode are set, and that the expected checksums are read.
Written by an AI assistant (Claude Code), 2026-12-13.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import wave2d_cluster as wc  # noqa: E402


def main():
    cdir = sys.argv[1]
    exp, iface_src = wc.read_plan(cdir)
    n = len(exp["nodes"])
    peers = {i: f"10.0.0.{20 + i}:4210" for i in range(n)}
    seen = {}
    for i in range(n):
        cfg = wc.plan_payload(cdir, i, peers, {"field_every": 50}, 123)
        assert cfg["gen"] == 123 and cfg["mode"]["field_every"] == 50 and cfg["node"]["idx"] == i
        faces = [f for f in cfg["field2d"]["faces"] if f["key"] == "interface"]
        assert len(faces) == len(cfg["ifaces"]) <= 4
        for e in cfg["ifaces"]:
            other = iface_src[(i, e["id"])]
            assert e["peer"] == peers[other], (i, e)
            seen.setdefault(e["id"], set()).add(i)
        assert exp["nodes"][i]["crc32"].startswith("0x")
    assert all(len(v) == 2 for v in seen.values()), seen
    print(f"cluster-configs  PASS ({n} devices, {len(seen)} links, each seen from both ends with its neighbour's address)")


if __name__ == "__main__":
    main()
