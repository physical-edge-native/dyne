#!/usr/bin/env python3
"""Central load against the number of devices: PENA's neighbour exchange versus one central computer (issue #246).

The design (what is measured, expected shape, proposed pass statements) is docs/design/2026-12-02-central-load.md,
written before the runs. Summary:
  problem: 2D heat (crates/heat2d-actor) in dyne-sim2d, every device a block of 16 x 16 points, sqrt(N) x sqrt(N)
           devices, h = 1/(grid - 1) (dyne-sim2d without a scene), dt = 0.2 h^2, alpha = 1
  (a) PENA: border values go device to device (counted from dyne-sim2d's per-device byte counts); the PC receives only
      the firmware's monitoring messages (field2d summary every 50 steps, rt and status every 100 steps; sizes from the
      firmware's templates in node-esp32/main/node_v2.c and dyne_mqtt.c, filled with full-length values)
  (b) central: each device sends its block every step (b1) or one reading every step (b2) to one computer, which steps
      the whole grid; its compute per step is measured as the wall time of a one-device dyne-sim2d run on that grid
      (the same WebAssembly solver; this shows the growth with N, not a real central computer's speed)

Counts of messages and bytes are deterministic and pinned for N = 4 and 16 (--check). Wall times are reported only.

Usage (repository root; after building dyne-sim2d and the heat2d actor, as scripts/ci-check.sh does):
  python scripts/central_load.py [--n 4,16,36,64,100,144] [--check] [--fig FILE] [--dat FILE] [--no-time]

Written by an AI assistant (Claude Code) for issue #246.
"""
import argparse
import math
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""
SIM = os.path.join(ROOT, "target", "release", "dyne-sim2d" + EXE)
WASM = os.path.join(ROOT, "crates", "heat2d-actor", "target", "wasm32-unknown-unknown", "release", "heat2d_actor.wasm")
BLOCK = 16
STEPS = 100
ALPHA = "1"
FIELD_EVERY, RT_EVERY = 50, 100     # firmware defaults (node_v2.c)
HDR = 24                            # wire format v2 header
STATE_MSG = BLOCK * BLOCK * 8 + HDR  # (b1) one block per step
READING_MSG = 8 + HDR                # (b2) one reading per step


def monitoring_sizes():
    """Bytes of the firmware's monitoring messages, from its templates with full-length values."""
    big = -1.2345678901234567e-300
    field2d = ('{"step":%d,"nx":%d,"ny":%d,"ix0":%d,"iy0":%d,"crc32":"0x%08X","min":%.17g,"max":%.17g}'
               % (9999999999, 255, 255, 65535, 65535, 0xFFFFFFFF, big, big))
    rt = ('{"step":%d,"window":%d,"step_ms":{"mean":%.3f},"compute_ms":{"mean":%.3f},"wire":2}'
          % (9999999999, 9999, 99999.999, 99999.999))
    status = '{"state":"%s","idx":%d,"up_s":%d,%s}' % ("running", 999, 99999999, '"step":%d' % 9999999999)
    return len(field2d), len(rt), len(status)


def run_sim(n, steps, px=None, py=None):
    side = int(round(math.sqrt(n)))
    px = side if px is None else px
    py = side if py is None else py
    g = BLOCK * side
    h = 1.0 / (g - 1)  # dyne-sim2d without a scene: h = 1/(nx - 1)
    dt = 0.2 * h * h   # r = alpha dt / h^2 = 0.2 (stable: <= 1/4)
    cmd = [SIM, "--wasm", WASM, "--px", str(px), "--py", str(py), "--nx", str(g), "--ny", str(g),
           "--dt", repr(dt), "--alpha", ALPHA, "--steps", str(steps)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.perf_counter() - t0
    if "PASS (bit-exact)" not in r.stdout:
        raise SystemExit(f"dyne-sim2d failed for N = {n}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout, wall


def device_traffic(out, steps):
    """Per-device bytes and messages per step sent to neighbours (dyne-sim2d's counters)."""
    sent = [(int(m.group(1)), int(m.group(2)))
            for m in re.finditer(r"^node\s+\d+: .* sent (\d+) \((\d+) B\)", out, re.M)]
    msgs = [s[0] / steps for s in sent]
    byts = [s[1] / steps for s in sent]
    return msgs, byts


def central_step_time(n, short=20, long=120):
    """Wall time of one step of the whole N-device grid on one device (difference of two runs)."""
    _, t1 = run_sim(n, short, 1, 1)
    _, t2 = run_sim(n, long, 1, 1)
    return max(0.0, (t2 - t1) / (long - short))


def measure(ns, timing=True):
    f2, rt, st = monitoring_sizes()
    rows = []
    for n in ns:
        out, _ = run_sim(n, STEPS)
        msgs, byts = device_traffic(out, STEPS)
        assert len(byts) == n, (n, len(byts))
        row = {
            "n": n,
            "dev_bytes_max": max(byts), "dev_bytes_mean": sum(byts) / n, "dev_msgs_max": max(msgs),
            "a_pc_msgs": n * (1 / FIELD_EVERY + 2 / RT_EVERY),
            "a_pc_bytes": n * (f2 / FIELD_EVERY + (rt + st) / RT_EVERY),
            "a_total_bytes": sum(byts) + n * (f2 / FIELD_EVERY + (rt + st) / RT_EVERY),
            "b_pc_msgs": float(n),
            "b1_pc_bytes": float(n * STATE_MSG), "b2_pc_bytes": float(n * READING_MSG),
            "b_mem_bytes": float(n * BLOCK * BLOCK * 8),
            "b_step_s": central_step_time(n) if timing else float("nan"),
        }
        rows.append(row)
        print(f"N {n:>4}: device (a) max {row['dev_bytes_max']:7.1f} B/step mean {row['dev_bytes_mean']:7.1f}; "
              f"PC (a) {row['a_pc_msgs']:6.2f} msg {row['a_pc_bytes']:8.1f} B/step | PC (b) {row['b_pc_msgs']:5.0f} msg "
              f"{row['b1_pc_bytes']:9.0f} B (b1) {row['b2_pc_bytes']:6.0f} B (b2), compute "
              f"{row['b_step_s'] * 1e3:8.3f} ms/step | total (a) {row['a_total_bytes']:9.1f} B/step", flush=True)
    return rows, (f2, rt, st)


# deterministic counts pinned for the check (N: dev_bytes_max, dev_bytes_mean, a_pc_bytes, b1_pc_bytes)
PINNED = {4: (328.0, 328.0, 18.16, 8288.0), 16: (656.0, 492.0, 72.64, 33152.0)}


def draw(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = [r["n"] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    ax = axs[0]
    ax.plot(ns, [r["a_pc_bytes"] for r in rows], "o-", color="#2c5aa0", label="(a) PENA: monitoring only")
    ax.plot(ns, [r["b1_pc_bytes"] for r in rows], "s-", color="#c0392b", label="(b1) central, full state")
    ax.plot(ns, [r["b2_pc_bytes"] for r in rows], "^--", color="#e67e22", label="(b2) central, one reading")
    ax.set_yscale("log")
    ax.set_title("bytes received by the PC per step")
    ax = axs[1]
    t = [r["b_step_s"] * 1e3 for r in rows]
    ax.plot(ns, t, "s-", color="#c0392b", label="(b) central: one step of the whole grid")
    ax.plot(ns, [0.0] * len(ns), "o-", color="#2c5aa0", label="(a) PENA: no field computation")
    ax.set_title("PC compute per step [ms] (this machine)")
    ax = axs[2]
    ax.plot(ns, [r["dev_bytes_max"] for r in rows], "o-", color="#2c5aa0", label="(a) largest per device")
    ax.plot(ns, [r["a_total_bytes"] for r in rows], "o--", color="#5d8fd6", label="(a) all devices")
    ax.plot(ns, [float(STATE_MSG)] * len(ns), "s-", color="#c0392b", label="(b1) per device")
    ax.plot(ns, [float(READING_MSG)] * len(ns), "^-", color="#e67e22", label="(b2) per device")
    ax.plot(ns, [r["b2_pc_bytes"] for r in rows], "^--", color="#f0a868", label="(b2) all devices")
    ax.set_yscale("log")
    ax.set_title("network traffic per step [B]")
    for ax in axs:
        ax.set_xlabel("number of devices N")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("2D heat, 16 x 16 points per device (dyne-sim2d)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def write_dat(rows, sizes, path):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# scripts/central_load.py (issue #246); monitoring message sizes field2d/rt/status = {sizes} B\n")
        f.write("# " + " ".join(keys) + "\n")
        for r in rows:
            f.write(" ".join(f"{r[k]:.6g}" for k in keys) + "\n")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", default="4,16,36,64,100,144")
    ap.add_argument("--check", action="store_true", help="N = 4 and 16 only: compare the counts with pinned values")
    ap.add_argument("--no-time", action="store_true", help="skip the wall-time runs of the central form")
    ap.add_argument("--fig")
    ap.add_argument("--dat")
    a = ap.parse_args()
    for p in (SIM, WASM):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p} (build dyne-sim2d and crates/heat2d-actor first)")
    ns = [4, 16] if a.check else [int(x) for x in a.n.split(",")]
    rows, sizes = measure(ns, timing=not (a.no_time or a.check))
    print(f"monitoring message sizes (firmware templates, full length): field2d {sizes[0]} B, rt {sizes[1]} B, "
          f"status {sizes[2]} B")
    if a.dat:
        write_dat(rows, sizes, a.dat)
    if a.fig:
        draw(rows, a.fig)
    if a.check:
        got = {r["n"]: (r["dev_bytes_max"], r["dev_bytes_mean"], r["a_pc_bytes"], r["b1_pc_bytes"]) for r in rows}
        ok = PINNED is not None and all(abs(got[n][i] - PINNED[n][i]) <= 1e-9 * max(1.0, abs(PINNED[n][i]))
                                        for n in PINNED for i in range(4))
        print("PASS" if ok else f"FAIL: got {got}, pinned {PINNED}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
