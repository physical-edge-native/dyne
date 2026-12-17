#!/usr/bin/env python3
"""Check scripts/hwday_split.py summarise on a run directory shaped like the hardware day's (issue #463).

  python scripts/tests/check_hwday_split.py PERF_LOG PLAN_DIR WORK_DIR

From a dyne-sim2d --perf-log file it builds what wave2d_cluster.py leaves after a run on the boards: the perf records
as dyne/node/<idx>/perf batches in an MQTT recording (perf_mqtt.jsonl), a result.json with the boards' done counters,
and the plan directory of dyne-split-plan. The summary of that directory must equal the summary of the log itself,
with the reported resends and the neighbours from the plan. Exit 1 otherwise. Standard library only.
Written by an AI assistant (Claude Code), 2026-12-17.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import coop_perf  # noqa: E402
import hwday_split  # noqa: E402


def main():
    log, plan, work = sys.argv[1:4]
    run, tx, rx, steps = coop_perf.load(log)
    shutil.rmtree(work, ignore_errors=True)
    rec_dir = os.path.join(work, "boards", "20261217-000000_split")
    os.makedirs(rec_dir)
    shutil.copytree(plan, os.path.join(work, "plan"))
    by_node = {}
    for r in tx + rx + steps:
        by_node.setdefault(r["node"], []).append(r)
    with open(os.path.join(rec_dir, "perf_mqtt.jsonl"), "w", encoding="utf-8") as f:
        for node, recs in sorted(by_node.items()):
            for i0 in range(0, len(recs), 20):
                batch = recs[i0:i0 + 20]
                payload = {"node": node, "steps": run["steps"], "i0": i0, "total": len(recs), "dropped": 0,
                           "recs": batch, "n": len(batch)}
                f.write(json.dumps({"t": 0.0, "topic": f"dyne/node/{node}/perf", "payload": payload}) + "\n")
    rows = [{"idx": n, "resend": 3, "replay": 1} for n in sorted(by_node)]
    json.dump({"pass": True, "rows": rows}, open(os.path.join(rec_dir, "result.json"), "w", encoding="utf-8"))

    from_dir = hwday_split.summarise(work)
    from_log = hwday_split.summarise(log)
    ok = True
    for k in ("boards", "steps", "median_step_ms", "slow_steps_over_100ms", "resends_in_log"):
        if from_dir[k] != from_log[k]:
            print(f"{k}: {from_dir[k]} from the directory, {from_log[k]} from the log")
            ok = False
    if from_dir.get("checksums_as_expected") is not True or from_dir.get("resends_reported") != 3 * len(rows):
        print(f"result.json not read: {from_dir.get('checksums_as_expected')}, {from_dir.get('resends_reported')}")
        ok = False
    nb = hwday_split.neighbours_from_plan(plan)
    if [p["neighbours"] for p in from_dir["per_board"]] != nb[:len(from_dir["per_board"])]:
        print(f"neighbours not from the plan: {[p['neighbours'] for p in from_dir['per_board']]} vs {nb}")
        ok = False
    print(f"hwday summarise: {'equal' if ok else 'DIFFERENT'} from a directory and from the log; "
          f"median step {from_dir['median_step_ms']} ms, {from_dir['slow_steps_over_100ms']} steps over 100 ms")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
