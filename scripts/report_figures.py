#!/usr/bin/env python3
"""Slide-size figures from published records (issue #204, step 2).

Each figure is 16:9 with large fonts, made only from a record or check that is already in the repository, and its
title says what it shows and whether it is from hardware or the simulator. The list of figures and numbers with their
sources is docs-site/results/index.md.

  python scripts/report_figures.py [--out docs-site/img/report]

Figures:
  room-completion-2026-11-21.png  coverage of the room's visible surfaces over time, hardware run of 2026-11-21
                                  (scripts/room_shape_completion.py on measured/2026-11-21-siteA-shape)
  imu-noise-2026-11-21.png        noise of the average of 7 devices against one device, hardware record of 2026-11-21
                                  (measured/2026-11-21-siteA-imu/analysis/extra.json)
  boundary.png                    interfaces and boundary of the tutorial room, with and without four regions
                                  (scripts/boundary_figure.py)

Needs numpy and matplotlib. Written by an AI assistant (Claude Code).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

SIZE = (13.333, 7.5)  # 16:9 in inches; 150 dpi gives 2000 x 1125 pixels
DPI = 150
INK, MUTED, GRID = "#1d1d1b", "#5b5b57", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"


def style(plt):
    plt.rcParams.update({
        "font.size": 20, "axes.titlesize": 24, "axes.labelsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18,
        "legend.fontsize": 18, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
        "axes.grid": True, "grid.color": GRID, "axes.titlelocation": "left", "axes.titlepad": 18,
    })


def completion(plt, out):
    """Coverage over time of the 2026-11-21 run, with the time to complete by the criterion fixed before measuring."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "completion.csv")
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "room_shape_completion.py"), "--csv", path,
                        "--quiet"], check=True, capture_output=True)
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
    t = [float(r["t_s"]) for r in rows]
    c = [float(r["coverage_pct"]) for r in rows]
    final = c[-1]
    band = 0.01 * final
    fig, ax = plt.subplots(figsize=SIZE)
    ax.axhspan(final - band, final + band, color=C1, alpha=0.12, lw=0, label=f"final coverage ±1 % ({final:.2f} %)")
    ax.plot(t, c, color=C1, lw=3, marker="o", ms=5)
    ax.axvline(320, color=C2, lw=2.5, ls="--")
    ax.text(314, min(c) + 0.5, "complete by the criterion\nfixed before measuring: 320 s", color=C2, va="bottom",
            ha="right", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    ax.set_xlabel("time from the start of the run [s]")
    ax.set_ylabel("visible surfaces covered [%]")
    ax.set_xlim(0, max(t) + 10)
    ax.set_title("Room shape from six devices: coverage over time (hardware, 2026-11-21)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def imu_noise(plt, np, out):
    """Noise reduction of the 7-device average per axis, against sqrt(7)."""
    ex = json.load(open(os.path.join(ROOT, "measured", "2026-11-21-siteA-imu", "analysis", "extra.json"),
                        encoding="utf-8"))
    names = ["ax", "ay", "az", "gx", "gy", "gz"]
    g7 = [ex["gain7"][k] for k in names]
    fig, ax = plt.subplots(figsize=SIZE)
    x = np.arange(6)
    ax.bar(x, g7, 0.6, color=C1, edgecolor="white", linewidth=2, label="measured, 7 devices")
    ax.axhline(np.sqrt(7), color=C2, ls="--", lw=2.5, label="√7 (independent noise)")
    for i, v in enumerate(g7):
        ax.text(i, v - 0.08, f"{v:.2f}", ha="center", va="top", color="white", fontweight="bold")
    ax.set_xticks(x, ["accel x", "accel y", "accel z", "gyro x", "gyro y", "gyro z"])
    ax.set_ylabel("noise of one device ÷\nnoise of the average")
    ax.set_ylim(0, 3.2)
    ax.set_title("Averaging seven IMUs on one board (hardware record, 2026-11-21)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def boundary(out):
    import boundary_figure as B
    B.draw(B.geometry(), out, font_scale=2.0, figsize=SIZE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "docs-site", "img", "report"))
    a = ap.parse_args(argv)
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    style(plt)
    made = []
    for name, fn in [("room-completion-2026-11-21.png", lambda p: completion(plt, p)),
                     ("imu-noise-2026-11-21.png", lambda p: imu_noise(plt, np, p))]:
        fn(os.path.join(a.out, name))
        made.append(name)
    boundary(os.path.join(a.out, "boundary.png"))
    made.append("boundary.png")
    print("report figures: " + ", ".join(made))
    return 0


if __name__ == "__main__":
    sys.exit(main())
