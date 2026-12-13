#!/usr/bin/env python3
"""How the room-shape error grows with the distance sensors' angle errors, and what calibration recovers (issue #153).

Runs dyne-sim2d with the shape solver on a scene (default: the measured 2026-11-21 room, the placement of the
hardware run) with one random angle error per device, drawn from N(0, sigma), for several sigmas and seeds.
The shape solver is told the scene's angles, as with uncalibrated servos. It reports dyne-sim2d's own score:
the mean and 95th percentile of |phi - truth| at the computed surface points, and the coverage.

This metric is dyne-sim2d's, not the one behind the "7.7 mm in the simulator" of README (which was scored against
the measured walls by another path); compare sigmas with each other, not with that number.

With --calibrate TARGET (step 2), each run first estimates every device's angle offset from 20 frames of the known
target TARGET (a scene file; default: the scene itself, i.e. its walls measured by hand) and tells the solver the
calibrated angles (dyne-sim2d --calibrate-yaw). The target is assumed to be known exactly, unless
--target-err-mm gives tape-measure errors to sweep (every vertex of the target off by N(0, S mm) in what the
calibration is told; dyne-sim2d --calibrate-target-err-mm).

  python scripts/yaw_error_sweep.py [--sigmas 0,0.5,1,2,3,5] [--seeds 1,2,3,4,5] [--steps 300] [--csv out.csv]
  python scripts/yaw_error_sweep.py --calibrate scene   # the same sweep with the calibration (step 2)
  python scripts/yaw_error_sweep.py --calibrate scene --sigmas 3 --seeds 1,2,3 --target-err-mm 0,5,10,20,50,100,200
  python scripts/yaw_error_sweep.py --check      # the small pinned case used by scripts/ci-check.sh

Standard library only. Written by an AI assistant (Claude Code).
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXE = ".exe" if os.name == "nt" else ""
SIM = os.path.join(ROOT, "target", "release", "dyne-sim2d" + EXE)
WASM = os.path.join(ROOT, "crates", "sdf2d-grid-actor", "target", "wasm32-unknown-unknown", "release",
                    "sdf2d_grid_actor.wasm")
SCENE = os.path.join(ROOT, "measured", "2026-11-21-siteA-shape", "scene", "room1120_meas.txt")

SURF = re.compile(r"shape: surface points (\d+) \| \|phi-truth\| mean ([0-9.]+) m p95 ([0-9.]+) m max ([0-9.]+) m")
COV = re.compile(r"shape: coverage ([0-9.]+)%")
YAW = re.compile(r"yaw error \(issue #153\): .* rms ([0-9.]+) deg, max \|e\| ([0-9.]+) deg")
CAL = re.compile(r"yaw calibration \(issue #153\): .* residual error rms ([0-9.]+) deg, max \|e\| ([0-9.]+) deg")

# The pinned case for CI (issue #153): seed 1, 300 steps, sigma 0 and 3 degrees; with the calibration (step 2), the
# 3-degree case must come back to these values (within 0.2 mm of the baseline's mean) with a residual below 0.05 deg.
CHECK = {0.0: ("0.0234", "0.0605"), 3.0: None, "calibrated 3.0": ("0.0235", "0.0598")}


def run(sim, wasm, scene, sigma, seed, steps, h, target=None, target_err_mm=0.0):
    cmd = [sim, "--wasm", wasm, "--scene", scene, "--px", "1", "--py", "1", "--h", str(h), "--steps", str(steps),
           "--seed", str(seed), "--quiet"]
    if sigma > 0:
        cmd += ["--yaw-error-sigma-deg", repr(sigma)]
    if target:
        cmd += ["--calibrate-yaw", target]
        if target_err_mm > 0:
            cmd += ["--calibrate-target-err-mm", repr(target_err_mm)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    m = SURF.search(out)
    c = COV.search(out)
    if p.returncode != 0 or not m or not c:
        raise SystemExit(f"dyne-sim2d failed ({p.returncode}):\n{out[-2000:]}")
    y = YAW.search(out)
    cal = CAL.search(out)
    return {
        "sigma_deg": sigma, "seed": seed,
        "yaw_rms_deg": float(y.group(1)) if y else 0.0,
        "yaw_max_deg": float(y.group(2)) if y else 0.0,
        "residual_rms_deg": float(cal.group(1)) if cal else None,
        "surface_points": int(m.group(1)),
        "err_mean_m": m.group(2), "err_p95_m": m.group(3), "err_max_m": m.group(4),
        "coverage_pct": c.group(1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sigmas", default="0,0.5,1,2,3,5", help="angle error sigmas in degrees")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--h", type=float, default=0.1)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--sim", default=SIM)
    ap.add_argument("--wasm", default=WASM)
    ap.add_argument("--csv", help="write every run as CSV")
    ap.add_argument("--calibrate", metavar="TARGET", help="calibrate against TARGET first ('scene' = the scene itself)")
    ap.add_argument("--target-err-mm", default="0",
                    help="with --calibrate: tape-measure errors of the target to sweep, mm (e.g. 0,5,10,20,50; issue #153)")
    ap.add_argument("--check", action="store_true", help="the pinned case for scripts/ci-check.sh")
    a = ap.parse_args(argv)

    if a.check:
        base = run(a.sim, a.wasm, a.scene, 0.0, 1, 300, 0.1)
        turned = run(a.sim, a.wasm, a.scene, 3.0, 1, 300, 0.1)
        print(f"sigma 0: mean {base['err_mean_m']} m p95 {base['err_p95_m']} m; "
              f"sigma 3 deg (rms {turned['yaw_rms_deg']} deg): mean {turned['err_mean_m']} m p95 {turned['err_p95_m']} m")
        cal = run(a.sim, a.wasm, a.scene, 3.0, 1, 300, 0.1, target=a.scene)
        print(f"calibrated (residual rms {cal['residual_rms_deg']} deg): mean {cal['err_mean_m']} m p95 {cal['err_p95_m']} m")
        ok = (base["err_mean_m"], base["err_p95_m"]) == CHECK[0.0] and float(turned["err_mean_m"]) > float(base["err_mean_m"])
        ok_cal = (cal["err_mean_m"], cal["err_p95_m"]) == CHECK["calibrated 3.0"] and cal["residual_rms_deg"] < 0.05
        print("PASS" if ok and ok_cal else "FAIL (the baseline moved, a 3-degree error did not raise the error, "
              "or the calibration did not bring it back)")
        return 0 if ok and ok_cal else 1

    sigmas = [float(s) for s in a.sigmas.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    target = None if not a.calibrate else (a.scene if a.calibrate == "scene" else a.calibrate)
    terrs = [float(t) for t in a.target_err_mm.split(",")] if target else [0.0]
    rows = []
    for te in terrs:
        for s in sigmas:
            for seed in seeds:
                r = run(a.sim, a.wasm, a.scene, s, seed, a.steps, a.h, target, te)
                r["target_err_mm"] = te
                rows.append(r)
    if a.csv:
        with open(a.csv, "w", encoding="utf-8") as f:
            keys = list(rows[0])
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"scene {os.path.relpath(a.scene, ROOT)}, {a.steps} steps, h = {a.h} m, seeds {a.seeds}"
          + (f", calibrated against {os.path.relpath(target, ROOT)}" if target else ""))
    print("| target error (mm) | sigma (deg) | residual angle rms (deg) | mean |phi-truth| (mm) | p95 (mm) | coverage (%) |")
    print("|---|---|---|---|---|---|")
    for te, s in [(te, s) for te in terrs for s in sigmas]:
        rs = [r for r in rows if r["sigma_deg"] == s and r["target_err_mm"] == te]
        res = [r["residual_rms_deg"] for r in rs if r["residual_rms_deg"] is not None]
        res_s = f"{sum(res) / len(res):.3f}" if res else "-"
        mean = sum(float(r["err_mean_m"]) for r in rs) / len(rs) * 1000
        p95 = sum(float(r["err_p95_m"]) for r in rs) / len(rs) * 1000
        cov = sum(float(r["coverage_pct"]) for r in rs) / len(rs)
        lo = min(float(r["err_mean_m"]) for r in rs) * 1000
        hi = max(float(r["err_mean_m"]) for r in rs) * 1000
        print(f"| {te:g} | {s:g} | {res_s} | {mean:.1f} ({lo:.1f}–{hi:.1f}) | {p95:.1f} | {cov:.1f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
