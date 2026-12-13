#!/usr/bin/env python3
"""Draw the figure that explains what a *boundary* is (GitHub issue #195).

The figure uses the room of the room tutorial (crates/dyne-sim2d/scenes/room6.txt, split into 8 x 4 regions as in
docs-site/guide/tutorial-room.md), because the record of the 2026-11-21 hardware room run is not published yet.

What it shows, in two panels:
  (a) every region is computed: each distance sensor's field of view (a 45-degree cone, cut where its rays first
      hit a wall or a piece of furniture), the regions, the interfaces between them, and the boundary, which here
      follows the room's outline;
  (b) the same room after the devices of four regions in the middle have left: the boundary now also runs around
      the hole they leave, inside the room and away from any wall, while the walls of furniture inside the
      computed regions are still not a boundary.

Terms, as in pena-meta's glossary.md (canonical, decision of 2026-11-28):
  region     the part of the space one device computes
  interface  the border between two neighbouring regions, where values are exchanged
  boundary   the edge of the region the devices currently compute, including the edges of holes left by devices
             that have left; boundary conditions close the computation there

The geometry (cones, regions, the boundary's length) is printed, and --check compares it with fixed values, so the
script can run in CI without comparing images. Needs numpy; matplotlib only for the picture.

Usage (from the repository root):
  python scripts/boundary_figure.py --out docs-site/img/boundary.png
  python scripts/boundary_figure.py --check            # no picture; geometry only

Written by an AI assistant (Claude Code) for issue #195.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import twin_demo  # noqa: E402

SCENE = os.path.join(ROOT, "crates", "dyne-sim2d", "scenes", "room6.txt")
H = 0.025          # grid spacing of the tutorial's shape run (m)
PX, PY = 8, 4      # regions of the tutorial
FOV_DEG = 45.0     # VL53L5CX field of view
RANGE = 4.0        # longest distance drawn (m)
RAYS = 31          # rays per cone
# Regions whose devices have left in panel (b): a 2 x 2 block of open floor in the middle of the room (bx, by).
# A device with distance sensors inside these regions has left too, so panel (b) leaves out it and its sensors.
LEFT = {(4, 1), (5, 1), (4, 2), (5, 2)}
# Fixed values for --check (from the first run, 2026-12-01). They change only if the scene or the split changes.
EXPECTED = {"devices": 9, "sensors": 54, "regions": 32, "interfaces_a": 52, "interfaces_b": 40, "devices_b": 7,
            "boundary_a_m": 12.6, "boundary_b_m": 17.1}


def split(n, p):
    """dyne-sim2d's split of n grid points into p blocks (the first n % p blocks get one point more)."""
    base, extra, out, i0 = n // p, n % p, [], 0
    for i in range(p):
        c = base + (1 if i < extra else 0)
        out.append((i0, c))
        i0 += c
    return out


def regions(bounds):
    """Rectangles of the PX x PY regions in metres, keyed by (bx, by). A region's edge lies half a grid step
    outside its first and last grid points, clipped to the room."""
    x0, y0, x1, y1 = bounds
    nx = int(round((x1 - x0) / H)) + 1
    ny = int(round((y1 - y0) / H)) + 1
    xs = [(max(x0, x0 + (i0 - 0.5) * H), min(x1, x0 + (i0 + c - 0.5) * H)) for i0, c in split(nx, PX)]
    ys = [(max(y0, y0 + (j0 - 0.5) * H), min(y1, y0 + (j0 + c - 0.5) * H)) for j0, c in split(ny, PY)]
    return {(bx, by): (xs[bx][0], ys[by][0], xs[bx][1], ys[by][1]) for bx in range(PX) for by in range(PY)}


def segments(sc):
    """All wall and furniture edges of the scene as line segments."""
    segs = []
    for poly in [sc["room"]] + sc["polys"]:
        for k in range(len(poly)):
            segs.append((poly[k], poly[(k + 1) % len(poly)]))
    return segs


def first_hit(px, py, ang, segs):
    """Distance along the ray from (px, py) at angle ang to the first segment, at most RANGE."""
    dx, dy = math.cos(ang), math.sin(ang)
    best = RANGE
    for (ax, ay), (bx, by) in segs:
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        t = ((ax - px) * ey - (ay - py) * ex) / den
        u = ((ax - px) * dy - (ay - py) * dx) / den
        if t > 1e-9 and -1e-9 <= u <= 1 + 1e-9 and t < best:
            best = t
    return best


def cones(sc):
    """Each sensor's field of view as a polygon: its position, then the first hits of RAYS rays across 45 degrees."""
    segs = segments(sc)
    out = []
    half = math.radians(FOV_DEG) / 2
    for s in sc["sensors"]:
        pts = [(s["x"], s["y"])]
        for k in range(RAYS):
            a = s["yaw"] - half + 2 * half * k / (RAYS - 1)
            d = first_hit(s["x"], s["y"], a, segs)
            pts.append((s["x"] + d * math.cos(a), s["y"] + d * math.sin(a)))
        out.append(pts)
    return out


def inside(regs, keys, x, y):
    return any(regs[k][0] <= x <= regs[k][2] and regs[k][1] <= y <= regs[k][3] for k in keys)


def edges(regs, present):
    """Split the edges of the present regions into interfaces (shared by two present regions) and boundary
    (bordering an absent region or the outside). Returns two lists of segments ((x0, y0), (x1, y1))."""
    inter, bound = [], []
    for (bx, by), (x0, y0, x1, y1) in regs.items():
        if (bx, by) not in present:
            continue
        for (nb, seg) in (((bx - 1, by), ((x0, y0), (x0, y1))), ((bx + 1, by), ((x1, y0), (x1, y1))),
                          ((bx, by - 1), ((x0, y0), (x1, y0))), ((bx, by + 1), ((x0, y1), (x1, y1)))):
            if nb in present:
                if (bx, by) < nb:  # count a shared edge once
                    inter.append(seg)
            else:
                bound.append(seg)
    return inter, bound


def length(segs):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)


def geometry():
    sc = twin_demo.parse_scene(SCENE)
    xs = [p[0] for p in sc["room"]]
    ys = [p[1] for p in sc["room"]]
    bounds = (min(xs), min(ys), max(xs), max(ys))
    regs = regions(bounds)
    all_r = set(regs)
    ia, ba = edges(regs, all_r)
    ib, bb = edges(regs, all_r - LEFT)
    devices = sorted({(round(s["x"], 3), round(s["y"], 3)) for s in sc["sensors"]})
    cn = cones(sc)
    stay = [not inside(regs, LEFT, s["x"], s["y"]) for s in sc["sensors"]]
    return {"scene": sc, "bounds": bounds, "regions": regs, "devices": devices,
            "a": (ia, ba, cn, devices),
            "b": (ib, bb, [c for c, k in zip(cn, stay) if k],
                  [d for d in devices if not inside(regs, LEFT, d[0], d[1])])}


def summary(g):
    return {"devices": len(g["devices"]), "sensors": len(g["scene"]["sensors"]), "regions": len(g["regions"]),
            "interfaces_a": len(g["a"][0]), "interfaces_b": len(g["b"][0]), "devices_b": len(g["b"][3]),
            "boundary_a_m": round(length(g["a"][1]), 3), "boundary_b_m": round(length(g["b"][1]), 3)}


def draw(g, out, font_scale=1.0, figsize=(11.5, 4.6)):
    """Draws the two panels into `out`. font_scale and figsize are for the slide-size version (issue #204)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sc, b = g["scene"], g["bounds"]
    ink, muted = "#333333", "#888888"
    c_cone, c_dev, c_bound, c_inter, c_gone = "#4a7fd4", "#2e9e57", "#c0392b", "#9a9a9a", "#eeeeee"
    fs = font_scale
    plt.rcParams.update({"font.size": 9 * fs, "axes.titlesize": 10 * fs})
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, key, title in ((axes[0], "a", "(a) Every region is computed"),
                           (axes[1], "b", "(b) The devices of four regions have left")):
        inter, bound, cns, devs = g[key]
        if key == "b":
            for k in LEFT:
                x0, y0, x1, y1 = g["regions"][k]
                ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], fc=c_gone, zorder=1.5, hatch="///", ec="#bbbbbb", lw=0)
            x0 = min(g["regions"][k][0] for k in LEFT)
            x1 = max(g["regions"][k][2] for k in LEFT)
            y0 = min(g["regions"][k][1] for k in LEFT)
            y1 = max(g["regions"][k][3] for k in LEFT)
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, "not computed\n(devices left)", ha="center", va="center",
                    fontsize=8 * fs, color="#555555", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        for pts in cns:
            ax.fill([p[0] for p in pts], [p[1] for p in pts], color=c_cone, alpha=0.07, lw=0, zorder=1)
        for k, p in enumerate(sc["polys"]):
            q = p + [p[0]]
            ax.fill([r[0] for r in q], [r[1] for r in q], color="#e8d9c4", ec="#8a6d45", lw=1, zorder=2)
            name = {"机": "desk", "ベッド": "bed", "本棚": "bookshelf"}.get(sc["names"][k] or "", "furniture")
            ax.text(sum(r[0] for r in p) / len(p), sum(r[1] for r in p) / len(p), name, ha="center",
                    va="center", fontsize=7 * fs, color="#6b5332", zorder=3)
        ring = sc["room"] + [sc["room"][0]]
        ax.plot([p[0] for p in ring], [p[1] for p in ring], color=ink, lw=1, zorder=3)
        for (p, q) in inter:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=c_inter, lw=0.8, ls="--", zorder=4)
        for (p, q) in bound:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=c_bound, lw=2.6, zorder=5, solid_capstyle="round")
        ax.scatter([d[0] for d in devs], [d[1] for d in devs], s=28 * fs * fs, color=c_dev, zorder=6)
        ax.set_aspect("equal")
        ax.set_xlim(b[0] - 0.12, b[2] + 0.12)
        ax.set_ylim(b[1] - 0.12, b[3] + 0.12)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c_cone, alpha=0.25, label="field of view of a distance sensor (45°)"),
        plt.Line2D([], [], marker="o", ls="", color=c_dev, label="device with distance sensors"),
        plt.Line2D([], [], color=c_inter, ls="--", lw=0.8, label="interface between two regions"),
        plt.Line2D([], [], color=c_bound, lw=2.6, label="boundary of the computed region"),
        plt.Rectangle((0, 0), 1, 1, fc="#e8d9c4", ec="#8a6d45", label="furniture (inside the computed region)"),
        plt.Rectangle((0, 0), 1, 1, fc=c_gone, ec="#bbbbbb", hatch="///", label="regions not computed"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3 if fs == 1.0 else 2, frameon=False, fontsize=8 * fs)
    fig.tight_layout(rect=(0, 0.13 if fs == 1.0 else 0.2, 1, 1))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="PNG to write (needs matplotlib)")
    ap.add_argument("--check", action="store_true", help="compare the geometry with the fixed values")
    a = ap.parse_args()
    g = geometry()
    s = summary(g)
    print("boundary figure: " + ", ".join(f"{k} {v}" for k, v in s.items()))
    ok = True
    if a.check:
        bad = {k: (s[k], v) for k, v in EXPECTED.items() if s[k] != v}
        ok = not bad
        print("PASS" if ok else f"FAIL: {bad}")
    if a.out:
        draw(g, a.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
