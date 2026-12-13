#!/usr/bin/env python3
"""Time until a hardware room shape is complete, from the PC dashboard's 5-second shape exports.

Reads a run folder laid out like measured/2026-11-21-siteA-shape/ (GitHub dyne issue #161):
  frames/<UTC time>_<n>/shape.csv   the whole shape field exported every 5 s (gx, gy, x, y, phi, d, w, truth)
  frames/<UTC time>_<n>/live.log    each device's step at that time
  run3/events.jsonl                 the run's events (the start is the first "running" status)
  scene/room1120_meas.txt           the measured room, for scoring

For each export it scores the estimated surface (the zero line of phi on observed cells) against the measured room
with the same code as scripts/twin_demo.py: the coverage of the visible surfaces (truth samples every h within 1.5 h
of a surface point) and the mean distance from all estimated surfaces to the measured room, the devices' own stands
included (the published 49 mm is for the walls only). With h = 0.1 m the measured room has 132 visible samples, so
one sample is 0.76 percentage points of coverage.

"Complete", as written in issue #161 before measuring: the first export after which the coverage stays within 1 % of
its final value (relative: for 83 %, within +-0.83 percentage points) until the end of the run. Time is counted from
the run's start, with the 5 s resolution of the exports.

Usage:
  python scripts/room_shape_completion.py                    # table and the result
  python scripts/room_shape_completion.py --csv out.csv      # also write the per-export table
  python scripts/room_shape_completion.py --check            # compare with the pinned values (CI)

Needs numpy. Written with an AI assistant (Claude Code).
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twin_demo import (dist_to_segments, marching_squares, parse_scene,  # noqa: E402
                       read_shape, truth_samples)

DEFAULT_DIR = os.path.join(HERE, "..", "measured", "2026-11-21-siteA-shape")
TOL = 0.01  # within 1 % of the final coverage (relative)

# Pinned for --check: (number of exports, index of the complete export, seconds from the start, final coverage %)
PINNED = (67, 63, 320.0, 84.85)


def run_start(events_path):
    """UNIX time of the first 'running' status in the run's events."""
    ts = []
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["topic"].endswith("/status") and e["msg"].get("state") == "running":
                ts.append(e["t"])
    if not ts:
        raise SystemExit("no 'running' status in %s" % events_path)
    return min(ts)


def export_time(folder):
    m = re.match(r"(\d{8}T\d{6}Z)_(\d+)$", os.path.basename(folder))
    if not m:
        return None, None
    t = dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    return t, int(m.group(2))


def steps_of(live_log):
    s = [int(m.group(1)) for m in re.finditer(r"\bstep (\d+)", open(live_log, encoding="utf-8").read())]
    return (min(s), max(s)) if s else (None, None)


def score(shape_csv, sc, truth_cache):
    g = read_shape(shape_csv)
    h = g["h"]
    if h not in truth_cache:
        truth_cache[h] = truth_samples(sc, h)
    tsegs, samples, visible = truth_cache[h]
    segs = marching_squares(g, 3 * h)
    if segs:
        mids = np.array([((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for (p, q, _, _) in segs])
        err = dist_to_segments(mids, tsegs)
        pts = np.array([p for (p, q, _, _) in segs] + [q for (p, q, _, _) in segs])
        dmin = np.sqrt(((samples[:, None, :] - pts[None]) ** 2).sum(-1)).min(1)
    else:
        err = np.zeros(0)
        dmin = np.full(len(samples), 1e9)
    covered = dmin < 1.5 * h
    cov = covered[visible].mean() * 100 if visible.any() else 0.0
    return cov, (err.mean() * 1000 if len(err) else float("nan")), len(segs)


def complete_index(cov, tol=TOL):
    final = cov[-1]
    band = tol * final
    k = len(cov) - 1
    while k > 0 and abs(cov[k - 1] - final) <= band:
        k -= 1
    return k


def analyse(run_dir):
    scene = glob.glob(os.path.join(run_dir, "scene", "*.txt"))
    events = glob.glob(os.path.join(run_dir, "run*", "events.jsonl"))
    if len(scene) != 1 or len(events) != 1:
        raise SystemExit("expected one scene/*.txt and one run*/events.jsonl in %s" % run_dir)
    sc = parse_scene(scene[0])
    t0 = run_start(events[0])
    rows, cache = [], {}
    for d in sorted(glob.glob(os.path.join(run_dir, "frames", "*"))):
        t, n = export_time(d)
        if t is None or not os.path.isfile(os.path.join(d, "shape.csv")):
            continue
        cov, err_mm, nseg = score(os.path.join(d, "shape.csv"), sc, cache)
        smin, smax = steps_of(os.path.join(d, "live.log")) if os.path.isfile(os.path.join(d, "live.log")) else (None, None)
        rows.append({"export": os.path.basename(d), "seq": n, "t_s": t - t0, "step_min": smin, "step_max": smax,
                     "coverage_pct": cov, "surface_err_mm": err_mm, "segments": nseg})
    if not rows:
        raise SystemExit("no exports under %s/frames" % run_dir)
    k = complete_index(np.array([r["coverage_pct"] for r in rows]))
    return rows, k, t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR, help="run folder (default: measured/2026-11-21-siteA-shape)")
    ap.add_argument("--csv", help="write the per-export table here")
    ap.add_argument("--check", action="store_true", help="compare with the pinned values")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    rows, k, t0 = analyse(a.dir)
    final = rows[-1]["coverage_pct"]
    if not a.quiet:
        print("run start (first running status): %s UTC" %
              dt.datetime.fromtimestamp(t0, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
        print("%-26s %7s %11s %9s %10s %5s" % ("export", "t [s]", "steps", "cover %", "err mm", "segs"))
        for i, r in enumerate(rows):
            steps = "%s-%s" % (r["step_min"], r["step_max"]) if r["step_min"] is not None else "-"
            mark = "  <- complete" if i == k else ""
            print("%-26s %7.1f %11s %9.2f %10.1f %5d%s" % (r["export"], r["t_s"], steps, r["coverage_pct"],
                                                         r["surface_err_mm"], r["segments"], mark))
    rk = rows[k]
    print("final coverage %.2f %% (last export); band +-%.2f points (1 %% of final)" % (final, TOL * final))
    print("complete at export %d of %d (%s): %.1f s from the start (resolution 5 s), device steps %s-%s, "
          "coverage %.2f %%, surface error %.1f mm" % (k + 1, len(rows), rk["export"], rk["t_s"], rk["step_min"],
                                                     rk["step_max"], rk["coverage_pct"], rk["surface_err_mm"]))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({kk: ("%.6g" % v if isinstance(v, float) else v) for kk, v in r.items()})
    if a.check:
        got = (len(rows), k, round(rk["t_s"], 1), round(final, 2))
        if PINNED is None or got != PINNED:
            print("FAIL: got %r, pinned %r" % (got, PINNED))
            return 1
        print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
