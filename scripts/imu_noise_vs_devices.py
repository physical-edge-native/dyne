#!/usr/bin/env python3
"""Noise of the fused angular rate against the number of devices, from the 2026-11-21 record (GitHub issue #240).

Record: measured/2026-11-21-siteA-imu/run2/imu_raw.csv (7 devices with accelerometer/gyroscope modules on one board,
synchronised time stamps). No hardware is needed.

Measure (fixed before computing; the same as the PC analysis of 2026-11-21, docs-site/results/imu-2026-11-21.md):
  - interval: the still part of the run, 06:40:10 to 06:53:40 JST (events.txt), less 5 s at each end: 800 s;
  - windows of 1 s (the same window as scripts/imu_record_replay.py); in each window, each device's mean angular rate;
  - each device's zero offset (its mean over the interval) is removed first;
  - the fused value of a set of n devices in a window is the mean of their offset-free window means. Only windows in
    which every device of the set has at least one sample are used (the record has gaps: 12.5 Hz, sent once a second);
  - noise = standard deviation over the windows of the fused value, per axis (gx, gy, gz), in rad/s.
  The fusion solver's output converges to this one-place mean within 1e-6 rad/s (scripts/imu_record_replay.py), far
  below the noise measured here, so the one-place mean stands for the fused output.

For every n from 1 to 7, all C(7, n) sets are evaluated (127 sets); the mean, minimum and maximum over the sets are
reported. Expectation for independent noise: for a set S, sqrt(sum of sigma_i^2) / n, with sigma_i each device's own
noise over the same windows; the ratio measured / expected shows correlation (ratio > 1: positively correlated noise).
The pairwise correlation of the devices' offset-free window means is also reported.

--check compares the per-n means with values pinned on 2026-12-02 (relative tolerance 1e-9: the numbers come from
sums of the same samples in the same order, so only the last bits of NumPy's summation can differ between platforms).

Usage (repository root; needs numpy, and matplotlib for --fig):
  python scripts/imu_noise_vs_devices.py [--check] [--fig figs/2026-12-02-imu-noise-vs-devices.png] [--dat FILE]

Written by an AI assistant (Claude Code) for issue #240.
"""
import argparse
import csv
import datetime as dt
import itertools
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "measured", "2026-11-21-siteA-imu", "run2", "imu_raw.csv")
JST = dt.timezone(dt.timedelta(hours=9))
STILL = ("06:40:10", "06:53:40")  # events.txt
TRIM_US = 5_000_000
WINDOW_US = 1_000_000
AXES = ("gx", "gy", "gz")
# mean over all sets of n devices of the noise [rad/s], per axis; pinned 2026-12-02 (see --check)
PINNED = {
    1: (5.9444759508048524e-05, 6.0767878258434805e-05, 6.074304884484746e-05),
    2: (4.200185256322647e-05, 4.388949280473671e-05, 4.354580414693264e-05),
    3: (3.414697736718391e-05, 3.647809113375944e-05, 3.580113328150655e-05),
    4: (2.941646912446454e-05, 3.213370552670063e-05, 3.114446643013e-05),
    5: (2.6166290329741087e-05, 2.922757730458072e-05, 2.7947706636194266e-05),
    6: (2.3758945326735045e-05, 2.712840865724606e-05, 2.557681269426856e-05),
    7: (2.1888749949048233e-05, 2.5533761913303168e-05, 2.3726437691394185e-05),
}


def us_jst(hms):
    h, m, s = map(int, hms.split(":"))
    return int(dt.datetime(2026, 11, 21, h, m, s, tzinfo=JST).timestamp() * 1e6)


def window_means(path=RECORD):
    """Per device and window: mean angular rate (NaN if no sample) and sample count."""
    lo, hi = us_jst(STILL[0]) + TRIM_US, us_jst(STILL[1]) - TRIM_US
    nw = (hi - lo) // WINDOW_US
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nodes = sorted({int(r["node"]) for r in rows})
    s = np.zeros((len(nodes), nw, 3))
    c = np.zeros((len(nodes), nw))
    for r in rows:  # file order: the same sums on every platform
        t = int(r["ts_us"])
        if lo <= t < lo + nw * WINDOW_US:
            i, w = nodes.index(int(r["node"])), (t - lo) // WINDOW_US
            s[i, w] += [float(r[k]) for k in AXES]
            c[i, w] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(c[..., None] > 0, s / np.maximum(c, 1)[..., None], np.nan)
    return nodes, m, c


def analyse(m, c):
    n_dev = m.shape[0]
    d = m - np.nanmean(m, axis=1)[:, None, :]  # zero offsets removed
    out = {}
    for n in range(1, n_dev + 1):
        meas, ratio, used = [], [], []
        for sub in itertools.combinations(range(n_dev), n):
            ok = np.all(c[list(sub)] > 0, axis=0)
            x = d[list(sub)][:, ok]                       # [n, windows, 3]
            fused = x.mean(axis=0).std(axis=0, ddof=1)
            sig = x.std(axis=1, ddof=1)                    # each device's own noise on the same windows
            expect = np.sqrt((sig ** 2).sum(axis=0)) / n
            meas.append(fused)
            ratio.append(fused / expect)
            used.append(int(ok.sum()))
        meas, ratio = np.array(meas), np.array(ratio)
        out[n] = {"sets": len(meas), "mean": meas.mean(0), "min": meas.min(0), "max": meas.max(0),
                  "ratio_mean": ratio.mean(0), "windows_min": min(used)}
    ok_all = np.all(c > 0, axis=0)
    iu = np.triu_indices(n_dev, 1)
    corr = [np.corrcoef(d[:, ok_all, k])[iu] for k in range(3)]
    return out, corr


def report(out, corr, nodes):
    print(f"devices {nodes}; noise = std of the 1 s fused mean over the still part, rad/s (x 1e-4 below)")
    print(" n  sets  windows   mean gx   gy     gz   |  min gx   gy     gz   |  max gx   gy     gz   | "
          "gain vs 1 (gx gy gz)  sqrt(n) | measured/expected-if-independent (gx gy gz)")
    one = out[1]["mean"]
    for n, r in out.items():
        g = one / r["mean"]
        print(f"{n:>2} {r['sets']:>5} {r['windows_min']:>8}   "
              + " ".join(f"{v * 1e4:6.3f}" for v in r["mean"]) + " | "
              + " ".join(f"{v * 1e4:6.3f}" for v in r["min"]) + " | "
              + " ".join(f"{v * 1e4:6.3f}" for v in r["max"]) + " | "
              + " ".join(f"{v:5.2f}" for v in g) + f"   {math.sqrt(n):5.2f} | "
              + " ".join(f"{v:5.3f}" for v in r["ratio_mean"]))
    for k, a in enumerate(AXES):
        print(f"pairwise correlation {a}: mean {corr[k].mean():+.3f}, min {corr[k].min():+.3f}, "
              f"max {corr[k].max():+.3f} (21 pairs, windows where all 7 have samples)")


def draw(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = np.array(list(out))
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for k, a in enumerate(AXES):
        ax = axs[k]
        mean = np.array([out[n]["mean"][k] for n in ns]) * 1e4
        lo = np.array([out[n]["min"][k] for n in ns]) * 1e4
        hi = np.array([out[n]["max"][k] for n in ns]) * 1e4
        ax.fill_between(ns, lo, hi, color="#4a7fd4", alpha=0.18, lw=0, label="range over all sets of n devices")
        ax.plot(ns, mean, "o-", color="#2c5aa0", label="mean over the sets")
        ax.plot(ns, mean[0] / np.sqrt(ns), "--", color="#c0392b", label="1 device / sqrt(n)")
        ax.set_title(f"angular rate {a[1]}")
        ax.set_xlabel("number of devices n")
        ax.set_xticks(ns)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("noise of the 1 s fused mean [1e-4 rad/s]")
    axs[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Still board, 2026-11-21 record (7 devices, 800 one-second windows)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def write_dat(out, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# n sets mean_gx mean_gy mean_gz min_gx min_gy min_gz max_gx max_gy max_gz [rad/s] "
                "(scripts/imu_noise_vs_devices.py, issue #240)\n")
        for n, r in out.items():
            f.write(f"{n} {r['sets']} " + " ".join(f"{v:.9e}" for v in np.concatenate([r['mean'], r['min'], r['max']]))
                    + "\n")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", default=RECORD)
    ap.add_argument("--check", action="store_true", help="compare the per-n means with the pinned values")
    ap.add_argument("--fig", help="write the figure (PNG; needs matplotlib)")
    ap.add_argument("--dat", help="write the numbers as a text table")
    a = ap.parse_args()
    nodes, m, c = window_means(a.record)
    out, corr = analyse(m, c)
    report(out, corr, nodes)
    if a.dat:
        write_dat(out, a.dat)
    if a.fig:
        draw(out, a.fig)
    if a.check:
        if PINNED is None:
            print("FAIL: no pinned values")
            return 1
        bad = [(n, list(out[n]["mean"]), PINNED[n]) for n in out
               if not np.allclose(out[n]["mean"], PINNED[n], rtol=1e-9, atol=0)]
        print("PASS" if not bad else f"FAIL: {bad}")
        return 0 if not bad else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
