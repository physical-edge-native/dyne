#!/usr/bin/env python3
"""One command per hardware-day split run (issue #463, for #340): plan, run on the boards, analyse, write results.

  python scripts/hwday_split.py run --split rect:2x2 --nodes 11,12,13,14 --broker 192.168.10.2 [--steps 200]
  python scripts/hwday_split.py run --split rect:1x4 ...
  python scripts/hwday_split.py run --split greedy:4 ...          (the optional third run)
  python scripts/hwday_split.py summarise RUN_DIR | PERF_LOG [--neighbours N,N,...]

`run` does, into one directory hwday_out/<time>_<split>/ (or --out):
  1. plan: `dyne-split-plan --split SPLIT --steps STEPS --out RUN/plan --check-wasm split_actor.wasm`, the boards'
     configurations and expected checksums, checked on simulated boards first;
  2. boards: `wave2d_cluster.py run --configs RUN/plan --nodes ... --perf-cap ...`, which injects, starts, collects
     and compares the checksums, and keeps the boards' perf log (perf_mqtt.jsonl);
  3. results: `summarise` of that run, written as RUN/results.json and RUN/results.md.
With --dry-run it prints the commands and does nothing else.

`summarise` reads a cooperative-run log (the boards' perf batches from an MQTT recording, or a dyne-sim2d --perf-log
file; format docs/design/2026-11-26-coop-perf-log.md) and reports the figures the hardware day compares
(docs/research/2026-12-16-board-step-loop-and-receive-model.md):
  - the median step (the time between the ends of consecutive steps over all boards) and the steps over 100 ms;
  - resends (from the boards' done statuses when the run directory has them, otherwise from the log's tx records);
  - per board: its median wait for the neighbours' values (t1 - t0), its compute (t2 - t1) and its neighbours;
  - the checksums (from the run directory's result.json).
Standard library only. Written by an AI assistant (Claude Code), 2026-12-17.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import coop_perf  # noqa: E402

SLOW_US = 100_000  # node-esp32's resend timeout (V2_TIMEOUT_US)
EXE = ".exe" if os.name == "nt" else ""


def median(v):
    return statistics.median(v) if v else float("nan")


def summarise_log(run, tx, steps, neighbours=None):
    """The hardware day's figures from one cooperative-run log."""
    ends = {}
    for r in steps:
        ends[r["step"]] = max(ends.get(r["step"], 0), r["t2"])
    order = sorted(ends)
    durations = [ends[b] - ends[a] for a, b in zip(order, order[1:])]
    nodes = sorted({r["node"] for r in steps})
    per = []
    for n in nodes:
        st = [r for r in steps if r["node"] == n]
        per.append({
            "board": n,
            "steps": len(st),
            "median_wait_ms": round(median([(r["t1"] - r["t0"]) / 1000.0 for r in st]), 3),
            "median_compute_ms": round(median([(r["t2"] - r["t1"]) / 1000.0 for r in st]), 3),
            "neighbours": (neighbours[n] if neighbours and n < len(neighbours) else None),
            "resends_in_log": sum(1 for r in tx if r["node"] == n and r.get("resend")),
        })
    return {
        "source": run.get("source"),
        "boards": len(nodes),
        "steps": len(order),
        "median_step_ms": round(median(durations) / 1000.0, 3),
        "slow_steps_over_100ms": sum(1 for d in durations if d > SLOW_US),
        "resends_in_log": sum(1 for r in tx if r.get("resend")),
        "per_board": per,
    }


def neighbours_from_plan(plan_dir):
    """Each board's number of neighbouring boards, from dyne-split-plan's expected.txt."""
    path = os.path.join(plan_dir, "expected.txt")
    if not os.path.exists(path):
        return None
    out = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^idx (\d+) .* links (\S*)", line)
        if m:
            out.append(len([x for x in m.group(2).split(",") if x]))
    return out


def summarise(path, neighbours=None):
    """`path` is a run directory of `run` (or of wave2d_cluster.py), or a perf log."""
    result = None
    if os.path.isdir(path):
        rec = [os.path.join(dp, f) for dp, _, fs in os.walk(path) for f in fs if f == "perf_mqtt.jsonl"]
        if not rec:
            raise SystemExit(f"{path}: no perf_mqtt.jsonl (was the run made with --perf-cap?)")
        run, tx, rx, steps = coop_perf.load_mqtt(rec[0])
        res_files = [os.path.join(dp, f) for dp, _, fs in os.walk(path) for f in fs if f == "result.json"]
        if res_files:
            result = json.load(open(res_files[0], encoding="utf-8"))
        if neighbours is None:
            neighbours = neighbours_from_plan(os.path.join(path, "plan"))
    else:
        run, tx, rx, steps = coop_perf.load(path)
    out = summarise_log(run, tx, steps, neighbours)
    if result is not None:
        out["checksums_as_expected"] = bool(result.get("pass"))
        out["resends_reported"] = sum(int(r.get("resend") or 0) for r in result.get("rows", []))
        out["replays_reported"] = sum(int(r.get("replay") or 0) for r in result.get("rows", []))
    return out


def markdown(s, title):
    lines = [f"# {title}", "",
             f"- boards: {s['boards']}, steps: {s['steps']} (source: {s['source']})",
             f"- median step: {s['median_step_ms']} ms; steps over 100 ms: {s['slow_steps_over_100ms']}",
             f"- resends: {s.get('resends_reported', s['resends_in_log'])}"
             + (f" (replays {s['replays_reported']})" if "replays_reported" in s else ""),
             ]
    if "checksums_as_expected" in s:
        lines.append(f"- every board's checksum as expected: {'yes' if s['checksums_as_expected'] else 'NO'}")
    lines += ["", "| board | neighbours | median wait (ms) | median compute (ms) | steps |", "|---:|---:|---:|---:|---:|"]
    for p in s["per_board"]:
        nb = "?" if p["neighbours"] is None else p["neighbours"]
        lines.append(f"| {p['board']} | {nb} | {p['median_wait_ms']} | {p['median_compute_ms']} | {p['steps']} |")
    return "\n".join(lines) + "\n"


def cmd_summarise(a):
    nb = [int(x) for x in a.neighbours.split(",")] if a.neighbours else None
    s = summarise(a.path, nb)
    print(markdown(s, f"Results: {a.path}"), end="")
    if a.json:
        json.dump(s, open(a.json, "w", encoding="utf-8"), indent=1)
    return 0


def cmd_run(a):
    run_dir = a.out or os.path.join(ROOT, "hwday_out", time.strftime("%Y%m%d-%H%M%S") + "_" + a.split.replace(":", "-"))
    plan = os.path.join(run_dir, "plan")
    py = sys.executable or "python3"
    plan_cmd = [os.path.join(ROOT, "target", "release", "dyne-split-plan" + EXE), "--out", plan, "--split", a.split,
                # the boards are the devices: their number is the device map's (issue #561: no silent number)
                "--devices", str(len(a.nodes.split(","))),
                "--steps", str(a.steps), "--grid", a.grid, "--check-wasm", a.wasm]
    run_cmd = [py, os.path.join(HERE, "wave2d_cluster.py"), "run", "--broker", a.broker, "--configs", plan,
               "--nodes", a.nodes, "--perf-cap", str(a.perf_cap), "--out", os.path.join(run_dir, "boards")]
    print("plan:   " + " ".join(plan_cmd))
    print("boards: " + " ".join(run_cmd))
    print(f"results: {os.path.join(run_dir, 'results.md')} and results.json")
    if a.dry_run:
        return 0
    os.makedirs(run_dir, exist_ok=True)
    if subprocess.call(plan_cmd) != 0:
        print("NOT RUN: the plan was refused or did not check out on simulated boards")
        return 2
    code = subprocess.call(run_cmd)
    try:
        s = summarise(run_dir)
    except SystemExit as e:
        print(f"no results: {e}")
        return code or 1
    s["split"], s["steps_requested"], s["boards_exit_code"] = a.split, a.steps, code
    json.dump(s, open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8"), indent=1)
    md = markdown(s, f"{a.split}, {a.steps} steps")
    open(os.path.join(run_dir, "results.md"), "w", encoding="utf-8").write(md)
    print(md, end="")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="plan, run on the boards, write the results")
    p.add_argument("--split", required=True, help="as dyne-split-plan: rect:2x2, rect:1x4, greedy:4, multilevel:4, best")
    p.add_argument("--nodes", required=True, help="node ids in device order")
    p.add_argument("--broker", required=True, help="MQTT broker address (the PC)")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--grid", default="41x41")
    p.add_argument("--perf-cap", type=int, default=4000, help="perf records per board (mode.perf_cap)")
    p.add_argument("--wasm", default=os.path.join(ROOT, "crates", "split-actor", "target", "wasm32-unknown-unknown",
                                                  "release", "split_actor.wasm"))
    p.add_argument("--out", help="run directory (default hwday_out/<time>_<split>)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p = sub.add_parser("summarise", help="the hardware day's figures from a run directory or a perf log")
    p.add_argument("path")
    p.add_argument("--neighbours", help="each board's number of neighbours, comma-separated (else from the plan)")
    p.add_argument("--json", help="also write the figures as JSON")
    a = ap.parse_args()
    return {"run": cmd_run, "summarise": cmd_summarise}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
