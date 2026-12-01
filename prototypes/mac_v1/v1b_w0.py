"""#319 V-1b W0 (design/319 15.4 / 15.5, the gate before any run): the exact E-7 velocity substituted into each
method's viscous operator; the truncation error tau = L_h u - lap u (the exact Laplacian at the point of the unknown)
on the rows next to a wall, its max over the wall-parallel and the wall-normal components, at t = 0.5, N = 32, 64,
128, with the state given as point values and as each method's own state average (the prototype: face averages; the
current: cell averages). Must reproduce design/319 15.2's table within 5 % per N.

  prototype  prototypes.mac_v1.mac.Grid.lap (the 5-point Laplacian, the tangential mirror at the walls)
  current    the library's viscous operator (basilisk_cupy.linear.viscosity.ViscosityProblem.residual: the stress form
             div(2 mu D(u)) with mu = 1, its ghosts from the CenteredNS box of cases.r0t_v1_b)

    python -m prototypes.mac_v1.v1b_w0            # docs/figures/mac_v1b_w0.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

from cases import r0_box_e7 as E

T = 0.5
# design/319 15.2's table (t = 0.5, A = 1.4987): N -> values
TABLE = {"prototype_parallel_point": {32: 71.8, 64: 70.2, 128: 69.8},
         "prototype_parallel_avg": {32: 94.7, 64: 93.4, 128: 93.1},
         "prototype_normal": {32: 0.247, 64: 0.0315, 128: 0.00396},
         "current_parallel_point": {32: 70.2, 64: 69.8, 128: 69.7},
         "current_normal_point": {32: 3.75, 64: 1.95, 128: 0.984},
         "current_normal_avg": {32: 5.03, 64: 2.60, 128: 1.31}}


def prototype(n, t=T):
    from prototypes.mac_v1.mac import Grid

    g = Grid(n, False)
    h = 1.0 / n
    (Xu, Yu), (Xv, Yv) = g.face_positions()
    out = {}
    nodes = np.arange(n + 1) * h
    X, Y = np.meshgrid(nodes, nodes, indexing="ij")
    P = E.psi(X, Y, t)
    states = {"point": (E.velocity(Xu, Yu, t)[0], E.velocity(Xv, Yv, t)[1]),
              "avg": ((P[:, 1:] - P[:, :-1]) / h, -(P[1:, :] - P[:-1, :]) / h)}     # the exact face averages
    for name, (u, v) in states.items():
        u, v = u.copy(), v.copy()
        u[0, :] = u[-1, :] = 0.0
        v[:, 0] = v[:, -1] = 0.0
        lu, lv = g.lap(u, v)
        tu = lu - E.laplacian(Xu, Yu, t)[0]
        tv = lv - E.laplacian(Xv, Yv, t)[1]
        # next to the y walls: the u faces of the rows j = 0, n-1 are wall-parallel; the v faces j = 1, n-1 normal
        par = max(np.abs(tu[1:-1, [0, -1]]).max(), np.abs(tv[[0, -1], 1:-1]).max())
        nor = max(np.abs(tv[:, [1, -2]][1:-1]).max(), np.abs(tu[[1, -2], :][:, 1:-1]).max())
        out[name] = {"parallel": float(par), "normal": float(nor)}
    return out


def current(n, t=T):
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.boundary import Dirichlet
    from basilisk_cupy.linear.viscosity import ViscosityProblem
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    h = 1.0 / n
    xc = (np.arange(n) + 0.5) * h
    Xc, Yc = np.meshgrid(xc, xc, indexing="ij")
    lu_e, lv_e = E.laplacian(Xc, Yc, t)
    out = {}
    states = {"point": E.velocity(Xc, Yc, t), "avg": E.cell_averages(n, t)}
    for name, (u, v) in states.items():
        g = CartesianGrid((n, n), ghosts=2)
        walls = {w: 0.0 for w in ("left", "right", "bottom", "top")}
        ns = CenteredNS(g, periodic=(), uf_normal=walls, tangential={w: Dirichlet(0.0) for w in walls}, mu=1.0)
        ns.u[0].interior, ns.u[1].interior = g.xp.asarray(u), g.xp.asarray(v)
        ns.u.fill_ghosts()
        prob = ViscosityProblem(ns.u, ns.mu, 1.0, 1.0)
        res = [np.zeros((n, n)), np.zeros((n, n))]
        a = list(ns.u)
        b = [np.asarray(c.interior).copy() for c in a]
        prob.residual(a, b, res)                      # res = b - u + dt/rho acc/h^2 = L_h u (b = u)
        tu, tv = np.asarray(res[0]) - lu_e, np.asarray(res[1]) - lv_e
        par = max(np.abs(tu[1:-1, [0, -1]]).max(), np.abs(tv[[0, -1], 1:-1]).max())
        nor = max(np.abs(tv[1:-1, [0, -1]]).max(), np.abs(tu[[0, -1], 1:-1]).max())
        out[name] = {"parallel": float(par), "normal": float(nor)}
    return out


def main(out="docs/figures/mac_v1b_w0.json"):
    rows = {}
    for n in (32, 64, 128):
        p, c = prototype(n), current(n)
        got = {"prototype_parallel_point": p["point"]["parallel"], "prototype_parallel_avg": p["avg"]["parallel"],
               "prototype_normal": p["point"]["normal"], "current_parallel_point": c["point"]["parallel"],
               "current_normal_point": c["point"]["normal"], "current_normal_avg": c["avg"]["normal"],
               "current_parallel_avg": c["avg"]["parallel"], "prototype_normal_avg": p["avg"]["normal"]}
        chk = {k: {"got": got[k], "table": TABLE[k][n], "within_5pct": abs(got[k] / TABLE[k][n] - 1) <= 0.05}
               for k in TABLE}
        rows[n] = {"values": got, "check": chk}
    ok = all(c["within_5pct"] for r in rows.values() for c in r["check"].values())
    ratio = {n: rows[n]["values"]["current_normal_point"] / rows[n]["values"]["current_parallel_point"]
             for n in rows}
    line = all(ratio[n] <= 0.1 for n in (64, 128)) and all(
        rows[2 * n]["values"]["current_normal_point"] <= 0.6 * rows[n]["values"]["current_normal_point"]
        for n in (32, 64))
    res = {"t": T, "rows": rows, "table_reproduced": ok, "current_normal_over_parallel": ratio,
           "premise_line_met": line}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


if __name__ == "__main__":
    r = main(*sys.argv[1:])
    for n, row in r["rows"].items():
        print(n, {k: ("%.4g/%.4g %s" % (v["got"], v["table"], "ok" if v["within_5pct"] else "NG"))
                  for k, v in row["check"].items()})
    print("table_reproduced", r["table_reproduced"], "premise_line_met", r["premise_line_met"])
