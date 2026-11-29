"""#178 (design/178 sections 13.3 / 13.4 (i)): of the required hydrostatic placements, how many have the interface
cutting a wall less than 1 cell from a corner of the box. Geometry only (no solver).

Placements: the plane n . (x - x0) = 0, n = (sin theta, cos theta), x0 = (0.5, 0.5 + offset), in the unit box (the
same plane as cases.r0p2_pressure_momentum.hydrostatic and design/checks/178_heights.plane).
  note 115   the 72 reduced conditions = 24 geometries (theta 0, 10, 26.565, 45 with offset 0.0137; theta 26.565, 45
             with offset 0.1171, 0.2313; N = 32, 64, 128) x 3 face densities (smooth, mean, gfm)
  audit      the 1850 of audit/d178/scan1850.py (N = 32, 64; theta = 0 .. 90 step 2.5; 13 equally spaced and 12
             random offsets in [-0.45, 0.45], default_rng(0), drawn in the same order); those with an interface
             cell (1794 in the audit) counted as such
Per placement: the points where the line meets the boundary, each one's distance ALONG THE WALL to the nearest
corner (in cells: times N), and the smallest of them. A line through a corner has distance 0.

    python -m cases.r0_178_corner_count      # docs/figures/r0_178_corner_count.json
"""

from __future__ import annotations

import json
import math
import os

import numpy as np


def wall_points(theta, offset):
    """The points where the plane meets the boundary of [0, 1]^2 (duplicates at corners merged)."""
    t = math.radians(theta)
    nx, ny = math.sin(t), math.cos(t)
    c = nx * 0.5 + ny * (0.5 + offset)           # nx x + ny y = c
    pts = []
    for x in (0.0, 1.0):                          # vertical walls
        if abs(ny) > 1e-15:
            y = (c - nx * x) / ny
            if -1e-12 <= y <= 1 + 1e-12:
                pts.append((x, min(max(y, 0.0), 1.0)))
    for y in (0.0, 1.0):                          # horizontal walls
        if abs(nx) > 1e-15:
            x = (c - ny * y) / nx
            if -1e-12 <= x <= 1 + 1e-12:
                pts.append((min(max(x, 0.0), 1.0), y))
    out = []
    for p in pts:
        if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-12 for q in out):
            out.append(p)
    return out


def corner_distance(p):
    """Distance along the wall from a boundary point to the nearest corner."""
    x, y = p
    on_v = min(x, 1 - x) < 1e-12                  # on a vertical wall: the distance is along y
    on_h = min(y, 1 - y) < 1e-12
    if on_v and on_h:
        return 0.0
    return min(y, 1 - y) if on_v else min(x, 1 - x)


def placement(n, theta, offset):
    pts = wall_points(theta, offset)
    d = [corner_distance(p) * n for p in pts]
    return {"n": n, "theta": theta, "offset": offset, "points": [list(p) for p in pts], "corner_cells": d,
            "min_cells": min(d) if d else None}


def note115():
    G = [(th, 0.0137) for th in (0.0, 10.0, 26.565, 45.0)] + [(th, off) for th in (26.565, 45.0)
                                                              for off in (0.1171, 0.2313)]
    return [placement(n, th, off) for th, off in G for n in (32, 64, 128)]


def audit1850():
    rng = np.random.default_rng(0)                # the audit's draw, in its order (n outer, theta, then offsets)
    J = []
    for n in (32, 64):
        for th in np.arange(0, 90.01, 2.5):
            for off in np.concatenate([np.linspace(-0.45, 0.45, 13), rng.uniform(-0.45, 0.45, 12)]):
                J.append((n, float(th), float(off)))
    return J


def has_interface(n, theta, offset):
    """An interface cell (1e-10 < c < 1 - 1e-10), as the audit counted (exact plane fractions)."""
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction

    t = math.radians(theta)
    nx, ny = math.sin(t), math.cos(t)
    c = np.asarray(to_numpy(fraction(CartesianGrid((n, n)), lambda x, y: -(nx * (x - 0.5) + ny * (y - 0.5 - offset)))))
    return bool(((c > 1e-10) & (c < 1 - 1e-10)).any())


def summary(rows, weight=1):
    th = (0.5, 1.0, 2.0)
    return {"placements": len(rows) * weight, **{"below_%g_cell" % x: sum(r["min_cells"] is not None and
                                                                         r["min_cells"] < x for r in rows) * weight
                                                 for x in th}}


def main():
    import warnings

    warnings.filterwarnings("ignore")
    n115 = note115()
    aud = [dict(placement(*a), interface=has_interface(*a)) for a in audit1850()]
    withi = [r for r in aud if r["interface"]]
    res = {"note115": {"geometries": n115, "geometries_summary": summary(n115),
                       "conditions_summary (x 3 face densities)": summary(n115, 3)},
           "audit1850": {"all": summary(aud), "with_interface": summary(withi),
                         "by_n": {n: summary([r for r in withi if r["n"] == n]) for n in (32, 64)},
                         "below_1_cell": [r for r in withi if r["min_cells"] < 1.0]}}
    with open(os.path.join("docs", "figures", "r0_178_corner_count.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("note 115:", res["note115"]["geometries_summary"], res["note115"]["conditions_summary (x 3 face densities)"])
    for r in n115:
        print("  N=%d theta=%g off=%g min %.3f cells %s" % (r["n"], r["theta"], r["offset"], r["min_cells"],
                                                           ["%.3f" % x for x in r["corner_cells"]]))
    print("audit:", res["audit1850"]["all"], "with an interface:", res["audit1850"]["with_interface"],
          res["audit1850"]["by_n"])


if __name__ == "__main__":
    main()
