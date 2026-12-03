"""#319 V-3 Y0 (design/319 17.3): the checks of the tools before the production.

  y06   Y0-6: the free stream with an oblique translation, U = (1, 0.37), a circular drop (radius 0.2) and oblique
        bands n = (1, 1), (1, 2), density ratio 1000, no viscosity, N = 32, 64, dt = 0.25 h, to t = 1 (one crossing
        of the box in x). Pass: the deviation from U <= 1e-8, the phase mass <= 1e-10, the total momentum <= 1e-9
        (R2's values).
"""

from __future__ import annotations

import math
import time

import numpy as np

from prototypes.mac_v2.runs2 import _nsteps
from prototypes.mac_v2.s1 import S1TwoPhase
from prototypes.mac_v2.tp import TwoPhaseGrid
from prototypes.mac_v3.transport3 import Transport3

U = (1.0, 0.37)


def initial_fraction(n, shape, refine=8):
    """The heavy phase's fraction: a circle (radius 0.2 at (0.5, 0.5)) or the periodic band cos(2 pi n.x) > 0."""
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction

    grid = CartesianGrid((n, n))
    if shape == "drop":
        fun = lambda x, y: 0.2 - ((x - 0.5) ** 2 + (y - 0.5) ** 2) ** 0.5       # noqa: E731
    else:
        a, b = shape
        fun = lambda x, y: np.cos(2 * math.pi * (a * x + b * y))               # noqa: E731
    return np.asarray(to_numpy(fraction(grid, fun, refine=refine)), float)


def y06(n=32, shape="drop", t_end=1.0, tol=1e-10):
    h = 1.0 / n
    g = TwoPhaseGrid(n, "periodic", rho=(1.0, 1e-3), mu=(0.0, 0.0))
    f = initial_fraction(n, shape)
    u, v = g.zeros()
    u += U[0]
    v += U[1]
    from prototypes.mac_v3.s1v3 import S1V3

    I = S1V3(g, tol=tol, uref=1.0)                            # PR #417: the predictor with A_T
    dt = 0.25 * h
    steps = _nsteps(t_end, dt)
    m0 = f.sum()
    mu0, mv0 = g.face_mass(f)
    P0 = np.array([(mu0 * u).sum(), (mv0 * v).sum()])
    dev = mass = mom = div = 0.0
    blew = None
    t0 = time.time()
    try:
        for s in range(steps):
            f, u, v = I.step(f, u, v, s * dt, dt)
            mu_, mv = g.face_mass(f)
            P = np.array([(mu_ * u).sum(), (mv * v).sum()])
            dev = max(dev, float(max(np.abs(u - U[0]).max(), np.abs(v - U[1]).max())))
            mass = max(mass, float(abs(f.sum() - m0) / m0))
            mom = max(mom, float(np.abs(P - P0).max() / np.abs(P0).max()))
            div = max(div, h * float(np.abs(g.div(u, v)).max()))
            if not np.isfinite(dev) or dev > 1.0:
                blew = "stopped at step %d" % (s + 1)
                break
    except RuntimeError as exc:
        blew = repr(exc)[:150]
    rec = {"n": n, "shape": shape if isinstance(shape, str) else list(shape), "steps": steps, "dev_max": dev,
           "mass_max": mass, "momentum_max": mom, "div_max": div, "blew": blew, "seconds": time.time() - t0,
           "margin_min": min((r["margin_min"] for r in I.T.records), default=None),
           "W_min": min((r.get("W_min", np.inf) for r in I.T.records), default=None),
           "f_min": float(f.min()), "f_max": float(f.max())}
    rec["pass"] = bool(not blew and dev <= 1e-8 and mass <= 1e-10 and mom <= 1e-9)
    return rec


def y07(n=32, kind="couette", position="centre"):
    """Y0-7 (PR #409): V-2's W3 group (viscosity ratio 55, density ratio 1) run with V-3's pieces (the PLIC
    transport, the node viscosity from the control-volume area fraction); compared with V-2's record (relative 1e-6)."""
    from prototypes.mac_v2 import runs2
    from prototypes.mac_v3.s1v3 import S1V3                   # PR #417: the predictor with A_T
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3

    saved = runs2.TwoPhaseGrid, runs2.S1TwoPhase
    runs2.TwoPhaseGrid, runs2.S1TwoPhase = TwoPhaseGridV3, S1V3
    try:
        return runs2.w3(kind=kind, n=n, ratio=(1.0, 55.0), position=position, shear="area")
    finally:
        runs2.TwoPhaseGrid, runs2.S1TwoPhase = saved


def y07_compare(records, n=32, kind="couette", position="centre"):
    """The V-3 run against V-2's record W3|kind|(1.0, 55.0)|position|n|harmonic_line: the max relative difference of
    the errors (max, L2 at the three fractions)."""
    v3 = y07(n, kind, position)
    v2 = records["W3|%s|(1.0, 55.0)|%s|%d|harmonic_line" % (kind, position, n)]
    rel = max(abs(a[q] - b[q]) / abs(b[q]) for a, b in zip(v3["errors"], v2["errors"]) for q in ("max", "L2"))
    return {"n": n, "kind": kind, "position": position, "v3_errors": v3["errors"], "v2_errors": v2["errors"],
            "max_relative_difference": rel, "pass": bool(rel <= 1e-6), "steps": v3["steps"], "blew": v3["blew"]}


# --- Y0-1 .. Y0-3: the normal / tangential split (errors3) ------------------------------------------------------------
def _ifaces():
    from prototypes.mac_v3.errors3 import Band, Circle, Plane

    return {"band(1,2)|periodic": (Band((1, 2), 0.1, 0.5), True, True),
            "drop|periodic": (Circle((0.5, 0.5), 0.2), True, True),
            "plane30|box": (Plane((0.5, 0.8660254037844386), 0.5 * (0.5 + 0.8660254037844386)), False, False)}


def _vel(X, Y):
    return np.sin(2 * math.pi * X) * np.cos(2 * math.pi * Y), -np.cos(2 * math.pi * X) * np.sin(2 * math.pi * Y)


def y01(ns=(32, 64)):
    """Error-free fields (the exact face averages): every e_n, e_tau, e_x, e_y <= 1e-13 in every region."""
    from prototypes.mac_v3.errors3 import exact_face_averages, split

    worst = 0.0
    for name, (iface, px, py) in _ifaces().items():
        for n in ns:
            U, Vv = exact_face_averages(n, _vel, px, py)
            s = split(n, U, Vv, U, Vv, iface, px, py, ns[0])
            for part in s.values():
                for reg in part.values():
                    for comp in reg.values():
                        worst = max(worst, comp["max"], comp["L2"])
    return {"worst": worst, "pass": bool(worst <= 1e-13)}


def y02(n=64):
    """Known errors d and 2 d (a smooth field, and one interface cell's faces only): every norm's ratio 2.000000 (6
    digits); the one-cell field: the band's max is its value, the interiors 0."""
    from prototypes.mac_v3.errors3 import exact_face_averages, positions, split

    ratios, onecell = [], []
    for name, (iface, px, py) in _ifaces().items():
        U, Vv = exact_face_averages(n, _vel, px, py)
        _, (Xu, Yu), (Xv, Yv) = positions(n, px, py)
        du, dv = 1e-3 * np.cos(3 * Xu + Yu), 1e-3 * np.sin(Xv - 2 * Yv)
        a = split(n, U + du, Vv + dv, U, Vv, iface, px, py, n)
        b = split(n, U + 2 * du, Vv + 2 * dv, U, Vv, iface, px, py, n)
        for part in a:
            for reg in a[part]:
                for comp in a[part][reg]:
                    for q in ("max", "L2"):
                        x, y = a[part][reg][comp][q], b[part][reg][comp][q]
                        if x > 0:
                            ratios.append(y / x)
        # one cell on the interface: its four faces carry the error 1e-3 in u (x faces) only
        sd = iface.sd((Xu[:-1] if not px else Xu) + 0.5 / n, Yu[:Xu.shape[0] - (0 if px else 1)], px, py) \
            if False else None
        from prototypes.mac_v3.errors3 import positions as _p
        (Xc, Yc), _, _ = _p(n, px, py)
        i, j = np.unravel_index(np.argmin(np.abs(iface.sd(Xc, Yc, px, py))), Xc.shape)
        du1 = np.zeros_like(U)
        du1[i, j] = 1e-3
        du1[(i + 1) % du1.shape[0] if px else i + 1, j] = 1e-3
        s = split(n, U + du1, Vv, U, Vv, iface, px, py, n)
        mx = max(s["mapped"]["band_cells"]["e_n"]["max"], s["mapped"]["band_cells"]["e_tau"]["max"])
        cell_val = 1e-3                                       # the mapped x error of that cell
        nxc, nyc = iface.normal(Xc[i, j], Yc[i, j], px, py)
        expect = max(abs(cell_val * nxc), abs(cell_val * nyc))
        inter = max(s["mapped"][k][c]["max"] for k in ("interior_heavy", "interior_light") for c in ("e_n", "e_tau"))
        onecell.append({"case": name, "band_max": mx, "expected": float(expect), "interior_max": inter})
        _ = sd
    ok_r = all(abs(r - 2.0) < 5e-7 for r in ratios)
    ok_1 = all(abs(o["band_max"] - o["expected"]) <= 1e-15 and o["interior_max"] == 0.0 for o in onecell)
    return {"ratios_min": min(ratios), "ratios_max": max(ratios), "count": len(ratios), "one_cell": onecell,
            "pass": bool(ok_r and ok_1)}


def band_count_formula(n, nvec, d, w, d0, offset=(0.5, 0.5)):
    """PR #416's line 1: the number of cells of the physical-width band of a periodic integer-normal band, counted
    from the lattice of the centres' normal coordinate (independent of errors3): the centre values of
    s = (n1 (i + 1/2) + n2 (j + 1/2)) / N - d (mod 1) are the levels (k + (n1 + n2) / 2) / N - d, each taken by N
    cells (gcd(n1, n2, N) = 1); a level is in the band when its distance in s to an edge (0 or w) is <= d0 |n|."""
    n1, n2 = nvec
    norm = math.hypot(n1, n2)
    cnt = 0
    for k in range(n):
        sk = ((k + offset[0] * n1 + offset[1] * n2) / n - d) % 1.0
        dist = min(abs(sk), abs(1 - sk), abs(sk - w))
        if dist <= d0 * norm + 1e-12:
            cnt += n
    return cnt


def y03(ns=(32, 64, 128, 256)):
    """The regions' areas: the physical-width band's area the same within 2 % on every N; the cell-count band
    shrinks as h."""
    from prototypes.mac_v3.errors3 import regions

    out = {}
    ok = True
    for name, (iface, px, py) in _ifaces().items():
        phys, cells = [], []
        for n in ns:
            c, _ = regions(n, iface, px, py, ns[0])
            phys.append(c["band_phys"].sum() / n ** 2)
            cells.append(c["band_cells"].sum() / n ** 2)
        spread = (max(phys) - min(phys)) / np.mean(phys)
        shrink = [cells[k] / cells[k + 1] for k in range(len(ns) - 1)]
        rec = {"band_phys_area": phys, "band_phys_spread": float(spread), "band_cells_area": cells,
               "band_cells_ratio": shrink}
        ok_shrink = all(1.8 <= s <= 2.2 for s in shrink)
        if name.startswith("band"):                       # PR #416: the integer-normal periodic band's lines
            d0 = 2.5 / ns[0]
            exact = 4 * d0 * iface.norm
            counts = [int(regions(n, iface, px, py, ns[0])[0]["band_phys"].sum()) for n in ns]
            formula = [band_count_formula(n, tuple(int(x) for x in iface.nv), iface.d, iface.w, d0) for n in ns]
            # C's minor 1 (stage-0 table): the u faces (i h, (j + 1/2) h) and the v faces ((i + 1/2) h, j h) too
            nv_ = tuple(int(x) for x in iface.nv)
            counts_u = [int(regions(n, iface, px, py, ns[0])[1]["band_phys"][0].sum()) for n in ns]
            counts_v = [int(regions(n, iface, px, py, ns[0])[1]["band_phys"][1].sum()) for n in ns]
            formula_u = [band_count_formula(n, nv_, iface.d, iface.w, d0, (0.0, 0.5)) for n in ns]
            formula_v = [band_count_formula(n, nv_, iface.d, iface.w, d0, (0.5, 0.0)) for n in ns]
            diffs = [abs(phys[k] - exact) for k in range(len(ns))]
            rec.update(counts=counts, formula=formula, exact_area=exact, area_diff=diffs, counts_u=counts_u,
                       formula_u=formula_u, counts_v=counts_v, formula_v=formula_v)
            ok = (ok and counts == formula and counts_u == formula_u and counts_v == formula_v
                  and all(dd <= 2.0 / n for dd, n in zip(diffs, ns)) and ok_shrink)
        else:
            ok = ok and spread <= 0.02 and ok_shrink
        out[name] = rec
    out["pass"] = bool(ok)
    return out


def y09(model_path=None):
    """Y0-9: the E' tool: (i) the same fields -> 0, (ii) a uniform du = (eps, 0) -> 1/2 eps^2 sum m (relative 1e-12),
    (iii) E'(0) of the perturbations L and S equal to design/checks/180_momentum_model.py --y7's construction
    (relative 1e-10; the model's masses are per unit length in y (rho h), the prototype's include V = h^2: the
    prototype's E' = h x the model's)."""
    import importlib.util
    import pathlib

    from prototypes.mac_v3.eprime import band_fraction, eprime, y7_fields
    from prototypes.mac_v3.grid3 import Grid3

    n = 64
    g = Grid3(n, True, True, rho=(1.0, 1e-3))
    f = band_fraction(n)
    mu, mv = g.face_mass(f)
    u, v = y7_fields(n, "L")
    r1 = eprime(u - u, v - v, mu, mv)
    eps = 1e-6
    r2 = eprime(np.full_like(u, eps), np.zeros_like(v), mu, mv) / (0.5 * eps * eps * mu.sum())
    root = pathlib.Path(model_path) if model_path else pathlib.Path(__file__).resolve().parents[2] / "design" / "checks"
    spec = importlib.util.spec_from_file_location("m180", root / "180_momentum_model.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    h = 1.0 / n
    a, b = 8 * h, 24 * h
    res = {}
    for ic in ("L", "S"):
        uu, vv = y7_fields(n, ic)
        mine = eprime(uu - 1.0, vv, mu, mv)
        I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        # the model's construction (y7_run's first lines): its u index d is the face x_{d+1}
        if ic == "L":
            psi = np.where(I == 25, 1.0, 0.0) * np.cos(2 * np.pi * 4 * J / n) * eps / (2 * np.pi * 4)
        else:
            psi = np.cos(2 * np.pi * 4 * I / n) * np.cos(2 * np.pi * 4 * J / n) * eps / (2 * np.pi * 4)
        uf = (np.roll(psi, -1, 1) - psi) / h
        vm = -(np.roll(psi, -1, 0) - psi) / h
        um = 1.0 + np.roll(uf, -1, 0)
        mum, mvm = M.MO.masses(n, 1e3, M.C, "dual", a, b)[0], M.cell_masses(n, 1e3, a, b)[0]
        e0 = 0.5 * float((mum[:, None] * (um - 1.0) ** 2).sum() + (mvm[:, None] * vm ** 2).sum())
        res[ic] = {"prototype": mine, "model_x_h": e0 * h, "relative": abs(mine - e0 * h) / (e0 * h)}
    ok = r1 == 0.0 and abs(r2 - 1) <= 1e-12 and all(x["relative"] <= 1e-10 for x in res.values())
    return {"same_fields": r1, "uniform_ratio": r2, "initial": res, "pass": bool(ok)}


def y05():
    """Y0-5: the reference implementation's self-tests pass (run as is), and the reading tool returns the same values
    and words as the reference on the same inputs (the reference's own synthetic runs: T3, T4, T7, T8, T9, T13, T14),
    plus the checks it leaves to the tool (status, points)."""
    import subprocess
    import sys

    from prototypes.mac_v3 import reading3 as R3

    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    self_test = subprocess.run([sys.executable, str(root / "design" / "checks" / "319_v3_seed_rule.py")],
                               capture_output=True, text=True)
    S = R3._seed_module()
    c, n0 = 4.5e-4, 2.22e-16
    t, xu, _ = S._decay(c, S.S_PROBE, 8, n0)
    same = []
    for probe in ((t, xu), (t, np.where(t > 0.3, np.nan, xu)), (t[t <= 0.5], xu[t <= 0.5]),
                  S._decay(1.0e-4, S.S_PROBE, 21, n0)[:2]):
        a, b = R3.seed_plan(n0, probe), S.plan(n0, probe)
        same.append(str(a) == str(b))
    same.append(str(R3.seed_plan(2e-9, (t, xu))) == str(S.plan(2e-9, (t, xu))))
    s1, s2, _ = S.seeds(n0, c)
    for r1, r2, nn in ((S._decay(c, s1, 3, n0), S._decay(c, s2, 4, n0), n0),
                       (S._decay(c, s1, 5, n0, rate=0.3), S._decay(c, s2, 6, n0, rate=0.3), n0),
                       (S._decay(c, s1, 3, n0), S._decay(c, s2, 4, n0), float("nan"))):
        a, b = R3.seed_verdict(r1, r2, nn), S.verdict(r1, r2, nn)
        same.append(a[0] == b[0])
    extra = [R3.seed_verdict(None, None, n0, runs=[{"status": "STOPPED"}])[0] == S.DIVERGED,
             R3.seed_verdict(None, None, n0, runs=[{"status": "UNCONVERGED"}])[0].startswith("確かめられない"),
             R3.seed_verdict(None, None, n0, runs=[{"status": "DONE", "points_ok": False}])[0].startswith("確かめられない"),
             R3.seed_plan(n0, (t, xu), probe_run={"status": "NONFINITE"})[0] == S.DIVERGED]
    return {"self_test_ok": self_test.returncode == 0 and self_test.stdout.strip().endswith("ok"), "same": same,
            "tool_checks": extra, "pass": bool(self_test.returncode == 0 and all(same) and all(extra))}


# --- Y0-10 a-d (PR #417): A_T ---------------------------------------------------------------------------------------
def y010():
    from cases.r0_shear import MU, RHO, Shear
    from prototypes.mac_v2.runs import layer_fraction
    from prototypes.mac_v2.transport import advect_rate
    from prototypes.mac_v3 import y5
    from prototypes.mac_v3.advect3 import advect_rate_T
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3

    out = {}
    rng = np.random.default_rng(3)
    # a: layers (V-2's W3 group, v = 0) and density ratio 1 (oblique band, drop): A_T = A_c (relative 1e-10)
    rel_a = 0.0
    g = TwoPhaseGridV3(32, "walls", rho=(1.0, 1e-3), mu=(1.0, 1 / 55.0), shear="area")
    for yi in (0.5, 0.5 + 0.5 / 32, 0.5 + 0.3 / 32):
        f = layer_fraction(32, yi)
        u, v = g.zeros()
        u += np.tile(np.sin(np.arange(32) / 5.0), (32, 1))
        a1, a2 = advect_rate(g, f, u, v), advect_rate_T(g, f, u, v)
        rel_a = max(rel_a, max(np.abs(x - y).max() / max(np.abs(x).max(), 1.0) for x, y in zip(a1, a2)))
    for shape in ((1, 2), "drop"):
        g1 = TwoPhaseGridV3(32, "periodic", rho=(1.0, 1.0), mu=(0.0, 0.0), shear="area")
        f = initial_fraction(32, shape)
        u, v = g1.zeros()
        u, v, _ = g1.project(u + rng.random(u.shape), v + rng.random(v.shape), f, 1e-13)
        a1, a2 = advect_rate(g1, f, u, v), advect_rate_T(g1, f, u, v)
        rel_a = max(rel_a, max(np.abs(x - y).max() / max(np.abs(x).max(), 1e-300) for x, y in zip(a1, a2)))
    out["a"] = {"rel": rel_a, "pass": bool(rel_a <= 1e-10)}
    # b: uniform velocity (oblique band, drop, density ratio 1000): A_T = 0
    mb = 0.0
    for shape in ((1, 2), "drop"):
        g2 = TwoPhaseGridV3(32, "periodic", rho=(1.0, 1e-3), mu=(0.0, 0.0), shear="area")
        f = initial_fraction(32, shape)
        u, v = g2.zeros()
        mb = max(mb, max(np.abs(x).max() for x in advect_rate_T(g2, f, u + 1.0, v + 0.37)))
    out["b"] = {"max": mb, "pass": bool(mb <= 1e-12)}
    # c: Y5 (density 1000 vs 1), N = 32, 64; d: tau halved
    rows, okc = [], True
    for nvec in ((1, 1), (1, 2)):
        for n in (32, 64):
            ex = Shear(n=nvec, U=(0.0, 0.0))
            f = np.asarray(ex.fraction_cells(n, 0.0), float)
            u, v = y5.exact(ex, n, 0.0)
            vals = {}
            for name, rho in (("1000", RHO), ("1", (1.0, 1.0))):
                gg = TwoPhaseGridV3(n, "periodic", rho=rho, mu=MU, shear="area")
                aT = advect_rate_T(gg, f, u, v)
                vals[name] = (max(np.abs(x).max() for x in aT), max(np.abs(x).max() for x in advect_rate(gg, f, u, v)))
            ok = vals["1000"][0] <= 2 * vals["1"][0]
            okc = okc and ok
            rows.append({"n_vec": list(nvec), "n": n, "A_T_1000": vals["1000"][0], "A_T_1": vals["1"][0],
                         "A_c_1000": vals["1000"][1], "A_c_1": vals["1"][1], "ok": bool(ok)})
    out["c"] = {"rows": rows, "pass": bool(okc)}
    out["d"] = {"note": "A_T is the exact limit (advect3): no small tau, Y0-10d does not apply", "pass": True}
    out["pass"] = all(out[k]["pass"] for k in "abcd")
    return out


# --- Y0-11 (#420, C's request 3; F's direction; E's review): the time order on a single-phase smooth unsteady flow --
Y011_LINE = (3.3, 4.7)          # the field-difference ratio r (V-1's 10.6 range for the second order), every pair
Y011_EXACT = 0.35               # the finest dt's error against the exact solution <= 0.35 x that of the run without
                                # advection (PR #420 E's important 1: a scheme that drops the advection passes r alone;
                                # 0.35, not 0.5: C's minor 1 -- the correct form's control gives ~0.2, half the
                                # advection 0.54; set before the run)


def _tg(n, t, nu, U):
    h = 1.0 / n
    nodes = np.arange(n + 1) * h
    X, Y = np.meshgrid(nodes, nodes, indexing="ij")
    P = np.sin(2 * math.pi * (X - U[0] * t)) * np.sin(2 * math.pi * (Y - U[1] * t)) / (2 * math.pi) \
        * math.exp(-8 * math.pi ** 2 * nu * t)
    return ((P[:, 1:] - P[:, :-1]) / h)[:-1, :] + U[0], (-(P[1:, :] - P[:-1, :]) / h)[:, :-1] + U[1]


def y011_run(dt, n=32, nu=0.01, T=0.25, U=(0.5, 0.3), path="i", no_advection=False, tol=1e-12, time_record=False):
    """C's configuration (#420): density 1 (f = 1), periodic, the Taylor-Green carried by U (psi above), the exact face
    averages at t = 0, S1 of the V-3 prototype to T with the fixed dt. path "i": V-2's grid + S1V3 (A_T, PLIC, area
    node viscosity); "ii": Grid3 + S1Box (no viscosity: nu must be 0). no_advection: the predictor's rate 0 and no
    transport (the control of E's important 1). Returns (u, v)."""
    from prototypes.mac_v3.grid3 import Grid3, S1Box
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3

    if path == "i":
        g = TwoPhaseGridV3(n, "periodic", rho=(1.0, 1.0), mu=(nu, nu), shear="area")
        I = S1V3(g, tol=tol, uref=1.0, advect=not no_advection)
    else:
        if nu:
            raise ValueError("path ii has no viscosity")
        g = Grid3(n, True, True, rho=(1.0, 1.0))
        I = S1Box(g, tol=tol, uref=1.0, advect=not no_advection)     # PR #420 C's minor 2: an explicit flag
    u, v = _tg(n, 0.0, nu, U)
    f = np.ones((n, n))
    taken = 0
    import warnings
    with warnings.catch_warnings(record=True) as ws:      # the dossier's convergence is COUNTED (stage 2), not assumed
        warnings.simplefilter("always")
        for s_ in range(int(round(T / dt))):
            f, u, v = I.step(f, u, v, s_ * dt, dt)
            taken = s_ + 1
            if time_record and not (np.isfinite(u).all() and np.isfinite(v).all()):
                break                            # E on #508: the dossier records a run stopped by a non-finite field
    unconv = sum(1 for w in ws if "convergence" in str(w.message) and "not reached" in str(w.message))
    if time_record:                              # #180 (the time gate): the ACTUAL steps / dt / t0 (default unchanged)
        from prototypes import dossier as DS     # stage 2 (E's dossier): written by the running code
        from prototypes.time_alignment import time_dict
        td = time_dict(taken, dt, 0.0, [])                # one maker for both (E on #519)
        tr = dict(td, t_end_target=T, t_measure_target=[])
        tr["dossier"] = DS.make(dict(td),
                                {"case": "Y0-11", "N": n, "nu": nu, "T": T, "U": list(U), "path": path,
                                 "no_advection": bool(no_advection), "tol": tol, "initial": "y0._tg at t = 0"},
                                DS.scheme_of(I),
                                {"unconverged": unconv, "status": "DONE" if taken == int(round(T / dt)) else "NONFINITE",
                                 "finite": DS.finite(u, v), "warnings": len(ws)})   # an exception leaves no record
        return u, v, tr
    return u, v


def y011(n=32, T=0.25, path="i"):
    """(1) the field-difference ratios r_k (max norm, both components) for dt = T/16 .. T/256 all in Y011_LINE;
    (2) the finest dt's max error against the exact solution <= Y011_EXACT x the same of the run without advection.
    A PASS says: the time order 2 and the advection present -- not that the advection rate is right (a speed off by
    25 % gives the ratio 0.25: PR #420 E's minor 1; the rate rests on other rows)."""
    nu = 0.01 if path == "i" else 0.0
    U = (0.5, 0.3)
    dts = [T / 2 ** k for k in range(4, 9)]
    fields = [y011_run(dt, n, nu, T, U, path) for dt in dts]
    d = [max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()) for a, b in zip(fields, fields[1:])]
    r = [d[k] / d[k + 1] for k in range(len(d) - 1)]
    ue, ve = _tg(n, T, nu, U)
    err = max(np.abs(fields[-1][0] - ue).max(), np.abs(fields[-1][1] - ve).max())
    na = y011_run(dts[-1], n, nu, T, U, path, no_advection=True)
    err_na = max(np.abs(na[0] - ue).max(), np.abs(na[1] - ve).max())
    # PR #420 E's minor 2: the control works -- the run without advection against the frozen exact solution (the
    # Taylor-Green not carried, decayed, plus U)
    fz = _tg(n, 0.0, 0.0, (0.0, 0.0))
    dec = math.exp(-8 * math.pi ** 2 * nu * T)
    frozen = max(np.abs(na[0] - (fz[0] * dec + U[0])).max(), np.abs(na[1] - (fz[1] * dec + U[1])).max())
    ok_r = all(Y011_LINE[0] <= x <= Y011_LINE[1] for x in r)
    ok_e = err <= Y011_EXACT * err_na
    return {"path": path, "nu": nu, "dts": dts, "differences": d, "r": r, "orders": [math.log2(x) for x in r],
            "error_exact": err, "error_exact_no_advection": err_na, "no_advection_vs_frozen": frozen,
            "ok_r": bool(ok_r), "ok_exact": bool(ok_e),
            "pass": bool(ok_r and ok_e)}
