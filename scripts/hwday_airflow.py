#!/usr/bin/env python3
"""One command for the 16-board airflow run of the hardware day (issue #551, for #548): configure, send the solver,
run on the boards, write the results.

  python scripts/hwday_airflow.py run --nodes 11,12,...,26 --broker 192.168.10.2              (no loss)
  python scripts/hwday_airflow.py run --nodes 11,12,...,26 --broker 192.168.10.2 --test-drop 0.1 --skip-actor
  python scripts/hwday_airflow.py run ... --split 8x2                                            (if time allows)

`run` does, into one directory hwday_out/<time>_airflow-<split>[_drop<p>]/ (or --out):
  1. configurations: `cargo run --release -p dyne-native --example g1_boards_loss -- --write RUN/plan --split SPLIT`,
     the 16 boards' configurations for the coarse room (32 x 16 x 12, 20 airflow steps) in dyne-split-plan's format
     (cfg_idx<i>.json, expected.txt with each board's expected CRC-32 from the PC's single run; tau and the inlet speed
     as exact bits). The same configurations give every expected CRC-32 on simulated boards (CI step 87);
  2. solver: `dyne_ota.py actor --wasm flow3d_actor.wasm --name flow3d_actor --nodes ...`, the device build with an
     8 KiB stack (3 pages; see WASM below; skip with --skip-actor once the boards have it);
  3. boards: `wave2d_cluster.py run --configs RUN/plan --nodes ... --perf-cap ... [--test-drop P]`, which sends each
     board its configuration with the real peers, starts, collects and compares the CRC-32s, and keeps the perf log;
  4. results: hwday_split.py's summary of that run (median step, steps over 100 ms, resends, per-board wait and
     compute, whether every CRC-32 is as expected), written as RUN/results.json and RUN/results.md.
--nodes gives the boards' node ids in board order (board i runs region i, x fastest). With --dry-run it prints the
commands and does nothing else.

The boards are the ESP32-DevKitC-VE (PSRAM); the solver's linear memory goes to PSRAM (docs/design/2026-12-18-g1-
status.md). Standard library only. Written by an AI assistant (Claude Code), 2026-12-26.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hwday_split  # noqa: E402

BOARDS = 16
# the device build (8 KiB stack, 3 pages of linear memory), as CI step 86 builds it:
#   cd crates/flow3d-actor && RUSTFLAGS="-C link-arg=-zstack-size=8192" cargo build --release \
#     --target wasm32-unknown-unknown --target-dir ../../target/flow3d-actor-small
WASM = os.path.join(ROOT, "target", "flow3d-actor-small", "wasm32-unknown-unknown", "release", "flow3d_actor.wasm")


def commands(a, run_dir):
    """The commands of a run, in order: (name, argv)."""
    py = sys.executable or "python3"
    plan = os.path.join(run_dir, "plan")
    nodes = a.nodes
    out = [("configurations", ["cargo", "run", "-q", "--release", "-p", "dyne-native", "--example", "g1_boards_loss",
                               "--", "--write", plan, "--split", a.split])]
    if not a.skip_actor:
        out.append(("solver", [py, os.path.join(HERE, "dyne_ota.py"), "actor", "--broker", a.broker, "--wasm", a.wasm,
                               "--name", "flow3d_actor", "--nodes", nodes]))
    boards = [py, os.path.join(HERE, "wave2d_cluster.py"), "run", "--broker", a.broker, "--configs", plan, "--nodes",
              nodes, "--perf-cap", str(a.perf_cap), "--out", os.path.join(run_dir, "boards")]
    if a.test_drop > 0:
        boards += ["--test-drop", str(a.test_drop)]
    out.append(("boards", boards))
    return out


def cmd_run(a):
    ids = [x for x in a.nodes.split(",") if x]
    if len(ids) != BOARDS:
        raise SystemExit(f"--nodes gives {len(ids)} node ids; the airflow runs on {BOARDS} boards (board i = region i)")
    tag = f"airflow-{a.split}" + (f"_drop{a.test_drop:g}" if a.test_drop > 0 else "")
    run_dir = a.out or os.path.join(ROOT, "hwday_out", time.strftime("%Y%m%d-%H%M%S") + "_" + tag)
    cmds = commands(a, run_dir)
    for name, argv in cmds:
        print(f"{name}: " + " ".join(argv))
    print(f"results: {os.path.join(run_dir, 'results.md')} and results.json")
    if a.dry_run:
        return 0
    os.makedirs(run_dir, exist_ok=True)
    code = 0
    for name, argv in cmds:
        code = subprocess.call(argv, cwd=ROOT)
        if code != 0 and name != "boards":
            print(f"NOT RUN: the {name} step failed (exit {code})")
            return 2
    try:
        s = hwday_split.summarise(run_dir)
    except SystemExit as e:
        print(f"no results: {e}")
        return code or 1
    s["split"], s["test_drop"], s["boards_exit_code"] = a.split, a.test_drop, code
    json.dump(s, open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8"), indent=1)
    md = hwday_split.markdown(s, f"airflow {a.split}, 20 airflow steps, test_drop {a.test_drop:g}")
    open(os.path.join(run_dir, "results.md"), "w", encoding="utf-8").write(md)
    print(md, end="")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="configure, send the solver, run on the boards, write the results")
    p.add_argument("--nodes", required=True, help="the 16 boards' node ids in board order (board i = region i)")
    p.add_argument("--broker", required=True, help="MQTT broker address (the PC)")
    p.add_argument("--split", default="4x4", choices=["4x4", "8x2"])
    p.add_argument("--test-drop", type=float, default=0.0, help="mode.test_drop: share of received datagrams dropped")
    p.add_argument("--perf-cap", type=int, default=4000, help="perf records per board (mode.perf_cap)")
    p.add_argument("--wasm", default=WASM)
    p.add_argument("--skip-actor", action="store_true", help="the boards already have flow3d_actor")
    p.add_argument("--out", help="run directory (default hwday_out/<time>_airflow-<split>)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = ap.parse_args()
    return {"run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
