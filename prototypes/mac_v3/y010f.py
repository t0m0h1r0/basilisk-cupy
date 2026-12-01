"""#319 V-3 Y0-10a and Y0-10f in the design's placements (design/319 17.2b (4), on both paths; C's important 1 on the
stage-0 table): path (i) = TwoPhaseGridV3 + advect3.advect_rate_T / Transport3 (A_c: mac_v2.transport.advect_rate);
path (ii) = Grid3 + grid3.advect_rate3 (consistent / not) / Transport3Box.

Y0-10a  density ratio 1: A_T = A_c within 1e-10 (relative to max|A_c|). Path (i): periodic bands n = (1, 1), (1, 2) and
        the drop; velocities: the Y5 exact face averages (the bands; Shear's own shape) and psi = 0.1 cos 2pi x
        cos 2pi y (all). Path (ii): the periodic band (1, 2) and the drop (psi), and the slip-wall box's 30-degree plane
        at 0 and 0.3 h (psi_box = 0.1 sin 2pi x sin 2pi y).
Y0-10b  uniform velocity (1, 0.37), density ratio 1000, the band (1, 2) and the drop, periodic, both paths: max|A_T|
        <= 1e-12.
Y0-10f  r(tau) = (u*(tau) - u) / tau of one transport step carried by the same velocity, r0 = 2 r(tau2) - r(tau1),
        tau1 = 1e-7, tau2 = 5e-8, both sweep orders: max|A_T - r0| <= 1e-5 max|r0| and
        max|A_T - r(tau1)| / max|A_T - r(tau2)| in [1.8, 2.2], per component. Path (i): Y5 (1, 1), (1, 2), ratio 1000,
        N = 32, 64, the exact face averages; the periodic layer y in [0.25 + h/2, 0.75 + h/2), N = 32, psi. Path
        (ii): the periodic band (1, 2), ratio 1000, N = 32, 64, psi_1 and psi_2 = 0.05 cos 4pi x cos 2pi y; the box's
        30-degree plane at 0 and 0.3 h, ratio 1000, N = 32, 64, psi_box. Fractions: exact areas (the bands: y1's
        layer fraction; the plane: gravity.half_plane_fraction).
        The drop (periodic, ratio 1000, N = 32, 64): a record only, max|A_T - r(tau)| at tau = 1e-6, 1e-7, 1e-8 and the
        ratios (sqrt 10 expected), both paths.
"""

from __future__ import annotations

import math

import numpy as np

TAU1, TAU2 = 1e-7, 5e-8
LINE_REL, RATIO = 1e-5, (1.8, 2.2)
TH30 = math.radians(30.0)
N30 = (math.sin(TH30), math.cos(TH30))


def psi_faces(n, psi, px=True, py=True):
    """Exact face averages of (d psi/dy, -d psi/dx) from psi at the nodes (discretely divergence-free)."""
    h = 1.0 / n
    xs = np.arange(n + 1) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    P = psi(X, Y)
    u = (P[:, 1:] - P[:, :-1]) / h                 # (n + 1, n): x faces i = 0..n
    v = -(P[1:, :] - P[:-1, :]) / h                # (n, n + 1)
    if px:
        u = u[:-1]
    if py:
        v = v[:, :-1]
    return u, v


PSI1 = lambda x, y: 0.1 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)  # noqa: E731
PSI2 = lambda x, y: 0.05 * np.cos(4 * np.pi * x) * np.cos(2 * np.pi * y)  # noqa: E731
PSIB = lambda x, y: 0.1 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)  # noqa: E731


def _band(n, nvec):
    from prototypes.mac_v3.y1 import layer_fraction
    from cases.r0_shear import Shear
    if nvec == "layer":
        return layer_fraction(n, (0, 1), 0.25 + 0.5 / n)
    return np.asarray(Shear(n=nvec, U=(0.0, 0.0)).fraction_cells(n, 0.0), float)


def _drop(n):
    from prototypes.mac_v3.y0 import initial_fraction
    return initial_fraction(n, "drop")


def _plane(n, c):
    from prototypes.mac_v3.gravity import half_plane_fraction
    d = N30[0] * 0.5 + N30[1] * 0.5 + c / n
    return half_plane_fraction(n, N30, d)


def path_i(n, rho, walls=False, carry="donor"):
    from cases.r0_shear import MU
    from prototypes.mac_v2.transport import advect_rate
    from prototypes.mac_v3.advect3 import advect_rate_T
    from prototypes.mac_v3.transport3 import Transport3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    g = TwoPhaseGridV3(n, "periodic", rho=rho, mu=MU, shear="area")
    return (g, (lambda f, u, v: advect_rate_T(g, f, u, v, carry=carry)), (lambda f, u, v: advect_rate(g, f, u, v)),
            Transport3(g, carry=carry))


def path_ii(n, rho, px=True, py=True, carry="donor"):
    from prototypes.mac_v3.grid3 import Grid3, Transport3Box, advect_rate3
    g = Grid3(n, px, py, rho=rho)
    return (g, (lambda f, u, v: advect_rate3(g, f, u, v, True, carry=carry)),
            (lambda f, u, v: advect_rate3(g, f, u, v, False)), Transport3Box(g, carry=carry))


def _rel(a, b):
    return max(float(np.abs(x - y).max()) / max(float(np.abs(y).max()), 1e-300) for x, y in zip(a, b))


def rate(T, f, u, v, tau, order):
    T.order = order
    out = T.step(f.copy(), u.copy(), v.copy(), u, v, tau)
    u1, v1 = out[1], out[2]
    return (u1 - u) / tau, (v1 - v) / tau


def f_check(T, AT, f, u, v, label):
    rows = []
    a = AT(f, u, v)
    for order in (0, 1):
        r1, r2 = rate(T, f, u, v, TAU1, order), rate(T, f, u, v, TAU2, order)
        for k, comp in enumerate(("u", "v")):
            r0 = 2 * r2[k] - r1[k]
            ext = float(np.abs(a[k] - r0).max()) / max(float(np.abs(r0).max()), 1e-300)
            d1, d2 = float(np.abs(a[k] - r1[k]).max()), float(np.abs(a[k] - r2[k]).max())
            ratio = d1 / d2 if d2 > 0 else float("inf")
            ok = ext <= LINE_REL and RATIO[0] <= ratio <= RATIO[1]
            rows.append({"case": label, "order": "xy" if order == 0 else "yx", "comp": comp, "extrap_rel": ext,
                         "ratio": ratio, "ok": bool(ok)})
    return rows


def drop_record(T, AT, f, u, v, label):
    a = AT(f, u, v)
    out = []
    for order in (0, 1):
        d = []
        for tau in (1e-6, 1e-7, 1e-8):
            r = rate(T, f, u, v, tau, order)
            d.append(max(float(np.abs(a[k] - r[k]).max()) for k in range(2)))
        out.append({"case": label, "order": "xy" if order == 0 else "yx", "diff": d,
                    "ratios": [d[0] / d[1], d[1] / d[2]]})
    return out


def y010a():
    from cases.r0_shear import Shear
    from prototypes.mac_v3.y5 import exact
    rows = []
    for nvec in ((1, 1), (1, 2), "drop"):
        n = 32
        g, AT, AC, _ = path_i(n, (1.0, 1.0))
        f = _drop(n) if nvec == "drop" else _band(n, nvec)
        vels = [("psi", psi_faces(n, PSI1))]
        if nvec != "drop":
            vels.append(("Y5 exact", exact(Shear(n=nvec, U=(0.0, 0.0)), n, 0.0)))
        for vn, (u, v) in vels:
            rows.append({"path": "i", "case": "%s %s" % (nvec, vn), "rel": _rel(AT(f, u, v), AC(f, u, v))})
    for nvec in ((1, 2), "drop"):
        n = 32
        g, AT, AC, _ = path_ii(n, (1.0, 1.0))
        f = _drop(n) if nvec == "drop" else _band(n, nvec)
        u, v = psi_faces(n, PSI1)
        rows.append({"path": "ii", "case": "%s psi" % (nvec,), "rel": _rel(AT(f, u, v), AC(f, u, v))})
    for c in (0.0, 0.3):
        n = 32
        g, AT, AC, _ = path_ii(n, (1.0, 1.0), False, False)
        f = _plane(n, c)
        u, v = psi_faces(n, PSIB, False, False)
        rows.append({"path": "ii", "case": "box plane 30 at %gh psi_box" % c, "rel": _rel(AT(f, u, v), AC(f, u, v))})
    for r in rows:
        r["ok"] = bool(r["rel"] <= 1e-10)
    return {"rows": rows, "pass": all(r["ok"] for r in rows)}


def y010b():
    rows = []
    for path in ("i", "ii"):
        for shape in ((1, 2), "drop"):
            n = 32
            g, AT, _, _ = (path_i if path == "i" else path_ii)(n, (1.0, 1e-3))
            f = _drop(n) if shape == "drop" else _band(n, shape)
            u, v = np.full((n, n), 1.0), np.full((n, n), 0.37)
            m = max(float(np.abs(x).max()) for x in AT(f, u, v))
            rows.append({"path": path, "case": str(shape), "max": m, "ok": bool(m <= 1e-12)})
    return {"rows": rows, "pass": all(r["ok"] for r in rows)}


def y010f(carry="donor"):
    from cases.r0_shear import Shear
    from prototypes.mac_v3.y5 import exact
    rows, drop = [], []
    for nvec in ((1, 1), (1, 2)):
        for n in (32, 64):
            g, AT, _, T = path_i(n, (1.0, 1e-3), carry=carry)
            f = _band(n, nvec)
            u, v = exact(Shear(n=nvec, U=(0.0, 0.0)), n, 0.0)
            rows += [dict(r, path="i") for r in f_check(T, AT, f, u, v, "Y5 %s N=%d" % (nvec, n))]
    g, AT, _, T = path_i(32, (1.0, 1e-3), carry=carry)
    u, v = psi_faces(32, PSI1)
    rows += [dict(r, path="i") for r in f_check(T, AT, _band(32, "layer"), u, v, "layer N=32 psi")]
    for n in (32, 64):
        for pn, psi in (("psi1", PSI1), ("psi2", PSI2)):
            g, AT, _, T = path_ii(n, (1.0, 1e-3), carry=carry)
            u, v = psi_faces(n, psi)
            rows += [dict(r, path="ii") for r in f_check(T, AT, _band(n, (1, 2)), u, v, "band (1,2) N=%d %s" % (n, pn))]
        for c in (0.0, 0.3):
            g, AT, _, T = path_ii(n, (1.0, 1e-3), False, False, carry=carry)
            u, v = psi_faces(n, PSIB, False, False)
            rows += [dict(r, path="ii") for r in f_check(T, AT, _plane(n, c), u, v,
                                                         "box plane 30 at %gh N=%d" % (c, n))]
        for path in ("i", "ii"):
            g, AT, _, T = (path_i if path == "i" else path_ii)(n, (1.0, 1e-3), carry=carry)
            u, v = psi_faces(n, PSI1)
            drop += [dict(r, path=path) for r in drop_record(T, AT, _drop(n), u, v, "drop N=%d psi" % n)]
    return {"rows": rows, "drop_record": drop, "pass": all(r["ok"] for r in rows)}


def run_all():
    out = {"a": y010a(), "b": y010b(), "f": y010f()}
    out["pass"] = all(out[k]["pass"] for k in "abf")
    return out
