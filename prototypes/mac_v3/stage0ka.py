"""#449 (B's decision 2): K-A's stage-0 checks (the plan's 3rd edition on #449; C OK 7325914643 with its minors, E's
major 1 and minors on 7325894399's 2nd edition). Lines and predictions fixed here before the runs (A's, weak).

  K0-1  degeneration: Y0-7 (V-2's W3, Couette, centre) with K-A            line: Y0-7's (relative <= 1e-6)   pred: pass
  K0-2  uniform flow: Y0-6 with K-A                                         line: Y0-6's                       pred: pass
  K0-3  the rate = T's limit: Y0-10f's placements with K-A's T and rate    line: Y0-10f's                     pred: pass
  K0-4a space order of the rate (no time): single phase, the Y0-11 field at t = 0 (Taylor-Green + (0.5, 0.3)), the
        predictor's rate A against -(u.grad)u's exact face averages (8-point Gauss), N = 32, 64, 128, both paths
                                     line: the slope 64 -> 128 of the max error >= 1.8   pred: K-A ~2, donor ~1 (record)
  K0-4b space order with the time error removed: Y0-11's configuration (path (i) nu = 0.01, path (ii) nu = 0, T = 0.25),
        N = 32, 64, 128, dt = T/64, T/128, T/256; R = 2u(T/256) - u(T/128); error = max|R - exact|
        premise (every N recorded; required at 64 and 128): max|R - R'| <= 0.01 error, R' = 2u(T/128) - u(T/64)
                                     line: the slope 64 -> 128 >= 1.8                       pred: K-A >= 1.8, donor ~1
  K0-4c the carried value alone (C's minor 2, E's major 1 (2)): one-dimensional periodic line, uniform flux, the dual
        volumes' exact averages of sin(2 pi x): (r) the rate (C = 0) against the exact flux difference; (s) the swept
        update at C = 0.3 for a distance 0.3 against the exact shift; N = 32, 64, 128
                                     line: the slope 64 -> 128 >= 2.7 (both)                 pred: K-A 3, donor 1
  K0-5  time order (a record): Y0-11 with K-A                               record                pred: ratio ~2
  K0-6  boundedness: Y7's 4 prototype runs with K-A    line: r_max <= 1 + 1e-6, margin_min, W_min >= 0   pred: pass
  K0-7  conservation: (a) Y0-11's single phase, both paths, N = 32, dt = T/64, every step |P(t) - P(0)| / (M U_ref);
        (b) Y7's 4 runs' momentum_diff_max / (M U_ref) (U_ref = 1)        line: both <= 1e-9     pred: 1e-14 level
  K0-8  the default reproduced: stage 0 with carry = "donor" against docs/figures/mac_v3_stage0.json (875d3db, except
        the time and commit fields), and stage 1's 3 runs (Y4 U, Y5 still N = 32, Y7 1e3 L) against
        docs/figures/mac_v3_stage1_rerun.json (except the time fields)  line: difference 0 (bitwise)   pred: 0
  K0-9  the sets: N = 16, periodic and walled, the layers (0, 1), (1, 2) and the drop; uniform cells, interior control
        volumes and interior faces (both kinds, both sweep directions) against loops written apart; and a MOVING case:
        one K-A step of path (i) on a drop carried by (0.5, 0.3) that changes the sets: the transport's sets equal the
        expectation from f^n and differ from f^{n+1}'s                    line: equal                pred: equal
  K0-10 mutants, each must be caught by the row named: (1) the sets from f^{n+1} -> K0-9; (2) the predictor's rate the
        donor's with K-A's T -> K0-3; (3a) a / b swapped in delta, (3b) C_e = 0 -> K0-11 (and K0-4c); (4) delta on the
        band faces too -> K0-11 (and K0-6: "caught" or "not caught" written as it comes)
        (the 2nd edition's (5) "flux mismatch" is dropped: the update stays the old flux form for any carried value,
        one value per face; no K-A-specific way breaks it; K0-7 still runs)
  K0-11 values (E's major 1 (1)): carry() against the formula written apart, random q, interior flags, flux signs,
        C in (0, 1), both kinds, periodic and walled, and the rate form            line: relative <= 1e-12
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

T_Y011, U_Y011 = 0.25, (0.5, 0.3)


def _slope(e):
    return [math.log2(e[k] / e[k + 1]) if e[k + 1] > 0 else float("inf") for k in range(len(e) - 1)]


# --- K0-11 -----------------------------------------------------------------------------------------------------------
def _expected_carry(q, interior, M, Phi, h, per, kind, rate):
    """design/180 2.2-2.4 written apart (loops)."""
    K = q.shape[0]
    nf = (K if per else K - 1) if kind == "centre" else (K if per else K + 1)
    out = np.zeros((nf,) + q.shape[1:])
    for k in range(nf):
        if kind == "centre":
            L, R, LL, RR = k, k + 1, k - 1, k + 2
        else:
            L, R, LL, RR = k - 1, k, k - 2, k + 1
        idx = [L, R, LL, RR]
        if per:
            idx = [i % K for i in idx]
            valid = [True] * 4
        else:
            valid = [0 <= i < K for i in idx]
        L, R, LL, RR = idx
        for j in np.ndindex(q.shape[1:]):
            m = M[(k,) + j]
            if m > 0:
                G, D, U, vG, vD, vU = L, R, LL, valid[0], valid[1], valid[2]
            else:
                G, D, U, vG, vD, vU = R, L, RR, valid[1], valid[0], valid[3]
            qG = q[(G,) + j] if vG else 0.0
            inner = vG and vD and vU and interior[(G,) + j] and interior[(D,) + j] and interior[(U,) + j]
            if inner:
                a, b = q[(D,) + j] - qG, qG - q[(U,) + j]
                if rate:
                    d = (2 * a + b) / 6
                else:
                    C = abs(Phi[(k,) + j]) / (h * h)
                    d = (1 - C) / 6 * ((2 - C) * a + (1 + C) * b)
                out[(k,) + j] = qG + d
            else:
                out[(k,) + j] = qG
    return out


def k011(seed=7, trials=24):
    from prototypes.mac_v3.ka import carry
    rng = np.random.default_rng(seed)
    worst = 0.0
    for t in range(trials):
        per, kind, rate = bool(t % 2), ("centre", "face")[(t // 2) % 2], bool((t // 4) % 2)
        n, m, h = 12, 5, 1.0 / 12
        K = n if (per or kind == "face") else n + 1
        q = rng.standard_normal((K, m))
        interior = rng.random((K, m)) < 0.7
        nf = (K if per else K - 1) if kind == "centre" else (K if per else K + 1)
        M = rng.standard_normal((nf, m))
        Phi = rng.uniform(0.0, 1.0, (nf, m)) * h * h * np.sign(rng.standard_normal((nf, m)))
        got = carry(q, interior, M, None if rate else Phi, h, per, kind, rate=rate)
        exp = _expected_carry(q, interior, M, Phi, h, per, kind, rate)
        worst = max(worst, float(np.abs(got - exp).max() / np.abs(exp).max()))
    return {"worst_rel": worst, "pass": bool(worst <= 1e-12)}


# --- K0-4c -----------------------------------------------------------------------------------------------------------
def k04c(ns=(32, 64, 128), C=0.3):
    from prototypes.mac_v3.ka import carry
    out = {}
    for mode in ("KA", "donor"):
        er, es = [], []
        for n in ns:
            h = 1.0 / n
            x = np.arange(n) * h                                   # the dual volumes [x - h/2, x + h/2]
            avg = lambda xc, s: (np.cos(2 * np.pi * (xc - h / 2 - s)) - np.cos(2 * np.pi * (xc + h / 2 - s))) \
                / (2 * np.pi * h)  # noqa: E731
            q = avg(x, 0.0)[:, None]
            interior = np.ones_like(q, bool)
            M = np.ones((n, 1))
            if mode == "KA":
                cr = carry(q, interior, M, None, h, True, "centre", rate=True)
            else:
                cr = q.copy()                                     # the donor (M > 0: G = the left volume k)
            # (r) the rate: -(F_{k+1/2} - F_{k-1/2}) / h against the exact -(q(x + h/2) - q(x - h/2)) / h
            xf = x + h / 2
            rate = -(cr - np.roll(cr, 1, 0))[:, 0] / h
            exact_rate = -(np.sin(2 * np.pi * xf) - np.sin(2 * np.pi * (xf - h))) / h
            er.append(float(np.abs(rate - exact_rate).max()))
            # (s) the swept update for a distance 0.3 at the Courant number C (velocity 1, dt = C h)
            steps = int(round(0.3 / (C * h)))
            qq = q.copy()
            Phi = np.full((n, 1), C * h * h)
            for _ in range(steps):
                cs = carry(qq, interior, M, Phi, h, True, "centre") if mode == "KA" else qq.copy()
                qq = qq - C * (cs - np.roll(cs, 1, 0))
            es.append(float(np.abs(qq[:, 0] - avg(x, steps * C * h)).max()))
        out[mode] = {"rate_err": er, "rate_slopes": _slope(er), "swept_err": es, "swept_slopes": _slope(es)}
    ka = out["KA"]
    out["pass"] = bool(ka["rate_slopes"][-1] >= 2.7 and ka["swept_slopes"][-1] >= 2.7)
    return out


# --- K0-4a -----------------------------------------------------------------------------------------------------------
def _tg_fields(x, y, U=U_Y011):
    s, c = np.sin, np.cos
    k = 2 * np.pi
    u = U[0] + s(k * x) * c(k * y)
    v = U[1] - c(k * x) * s(k * y)
    ux, uy = k * c(k * x) * c(k * y), -k * s(k * x) * s(k * y)
    vx, vy = k * s(k * x) * s(k * y), -k * c(k * x) * c(k * y)
    return u, v, u * ux + v * uy, u * vx + v * vy


def k04a(ns=(32, 64, 128)):
    from prototypes.mac_v3.y0 import _tg
    from prototypes.mac_v3.y010f import path_i, path_ii
    gx, gw = np.polynomial.legendre.leggauss(8)
    out = {}
    for path in ("i", "ii"):
        for carry in ("KA", "donor"):
            errs = []
            for n in ns:
                h = 1.0 / n
                g, AT, _, _ = (path_i if path == "i" else path_ii)(n, (1.0, 1.0), carry=carry)
                f = np.ones((n, n))
                u, v = _tg(n, 0.0, 0.0, U_Y011)
                au, av = AT(f, u, v)
                i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
                ex_u = sum(w * _tg_fields(i * h, (j + 0.5 + 0.5 * p) * h)[2] for p, w in zip(gx, gw)) / 2
                ex_v = sum(w * _tg_fields((i + 0.5 + 0.5 * p) * h, j * h)[3] for p, w in zip(gx, gw)) / 2
                errs.append(float(max(np.abs(au + ex_u).max(), np.abs(av + ex_v).max())))
            out["%s|%s" % (path, carry)] = {"err": errs, "slopes": _slope(errs)}
    out["pass"] = bool(all(out["%s|KA" % p]["slopes"][-1] >= 1.8 for p in ("i", "ii")))
    return out


# --- K0-4b / K0-5 / K0-7 (a) ----------------------------------------------------------------------------------------
def _y011_job(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y011_run
    path, n, k, carry = a
    nu = 0.01 if path == "i" else 0.0
    if carry == "KA":
        with default_ka():
            u, v = y011_run(T_Y011 / 2 ** k, n=n, nu=nu, T=T_Y011, U=U_Y011, path=path)
    else:
        u, v = y011_run(T_Y011 / 2 ** k, n=n, nu=nu, T=T_Y011, U=U_Y011, path=path)
    return a, (u, v)


def k04b(fields):
    from prototypes.mac_v3.y0 import _tg
    out = {}
    for path in ("i", "ii"):
        nu = 0.01 if path == "i" else 0.0
        for carry in ("KA", "donor"):
            errs, prem = [], []
            for n in (32, 64, 128):
                u6, u7, u8 = (fields[(path, n, k, carry)] for k in (6, 7, 8))
                R = [2 * b - a for a, b in zip(u7, u8)]
                R2 = [2 * b - a for a, b in zip(u6, u7)]
                ue, ve = _tg(n, T_Y011, nu, U_Y011)
                e = float(max(np.abs(R[0] - ue).max(), np.abs(R[1] - ve).max()))
                d = float(max(np.abs(R[0] - R2[0]).max(), np.abs(R[1] - R2[1]).max()))
                errs.append(e)
                prem.append({"n": n, "shift_diff": d, "ratio": d / e if e > 0 else float("inf"), "ok": bool(d <= 0.01 * e)})
            out["%s|%s" % (path, carry)] = {"err": errs, "slopes": _slope(errs), "premise": prem}
    ok = True
    for p in ("i", "ii"):
        r = out["%s|KA" % p]
        prem_ok = all(x["ok"] for x in r["premise"] if x["n"] in (64, 128))
        r["word"] = ("確かめられない（前提）" if not prem_ok else
                     ("通る" if r["slopes"][-1] >= 1.8 else "通らない"))
        ok = ok and r["word"] == "通る"
    out["pass"] = bool(ok)
    return out


def k07a(n=32):
    from prototypes.mac_v3.grid3 import Grid3, S1Box
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y0 import _tg
    out = {}
    for path in ("i", "ii"):
        if path == "i":
            g = TwoPhaseGridV3(n, "periodic", rho=(1.0, 1.0), mu=(0.01, 0.01), shear="area")
            I = S1V3(g, tol=1e-12, uref=1.0, carry="KA")
        else:
            g = Grid3(n, True, True, rho=(1.0, 1.0))
            I = S1Box(g, tol=1e-12, uref=1.0, carry="KA")
        u, v = _tg(n, 0.0, 0.01 if path == "i" else 0.0, U_Y011)
        f = np.ones((n, n))
        mu_, mv = g.face_mass(f)
        P0 = np.array([(mu_ * u).sum(), (mv * v).sum()])
        M = float(mu_.sum())
        uref = float(max(np.abs(u).max(), np.abs(v).max()))
        dt = T_Y011 / 64
        worst = 0.0
        for s_ in range(64):
            f, u, v = I.step(f, u, v, s_ * dt, dt)
            mu_, mv = g.face_mass(f)
            P = np.array([(mu_ * u).sum(), (mv * v).sum()])
            worst = max(worst, float(np.linalg.norm(P - P0)) / (M * uref))
        out[path] = worst
    out["pass"] = bool(max(out["i"], out["ii"]) <= 1e-9)
    return out


# --- K0-9 ------------------------------------------------------------------------------------------------------------
def _exp_uniform(f, r1, r2, px, py):
    n0, n1 = f.shape
    rho = r1 * f + r2 * (1 - f)
    U = np.zeros_like(f, bool)
    for i in range(n0):
        for j in range(n1):
            ok = True
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if px:
                        a %= n0
                    elif not 0 <= a < n0:
                        continue
                    if py:
                        b %= n1
                    elif not 0 <= b < n1:
                        continue
                    if abs(rho[a, b] - rho[i, j]) > 1e-12 * abs(rho[i, j]):
                        ok = False
            U[i, j] = ok
    return U


def _exp_cv(U, px, py):
    n0, n1 = U.shape
    mu = np.zeros((n0 if px else n0 + 1, n1), bool)
    for i in range(mu.shape[0]):
        for j in range(n1):
            if px:
                mu[i, j] = U[i, j] and U[(i - 1) % n0, j]
            elif 1 <= i <= n0 - 1:
                mu[i, j] = U[i, j] and U[i - 1, j]
    mv = np.zeros((n0, n1 if py else n1 + 1), bool)
    for i in range(n0):
        for j in range(mv.shape[1]):
            if py:
                mv[i, j] = U[i, j] and U[i, (j - 1) % n1]
            elif 1 <= j <= n1 - 1:
                mv[i, j] = U[i, j] and U[i, j - 1]
    return mu, mv


def k09():
    from prototypes.mac_v3.ka import carry, cv_masks, uniform_cells
    from prototypes.mac_v3.y0 import initial_fraction
    from prototypes.mac_v3.y1 import layer_fraction
    n, r1, r2 = 16, 1.0, 1e-3
    fields = {"layer01": layer_fraction(n, (0, 1), 0.3), "layer12": layer_fraction(n, (1, 2), 0.3),
              "drop": initial_fraction(n, "drop")}
    rows, ok = [], True
    rng = np.random.default_rng(5)
    for name, f in fields.items():
        for px, py in ((True, True), (True, False), (False, False)):
            U = uniform_cells(f, r1, r2, px, py)
            Ue = _exp_uniform(f, r1, r2, px, py)
            mu, mv = cv_masks(U, px, py)
            mue, mve = _exp_cv(Ue, px, py)
            same = bool(np.array_equal(U, Ue) and np.array_equal(mu, mue) and np.array_equal(mv, mve))
            # the interior faces: carry()'s inner flags against the loops (both kinds, both directions)
            for q_, m_, per, kind in ((np.zeros(mu.shape), mu, px, "centre"), (np.zeros(mv.shape), mv, px, "face"),
                                      (np.zeros(mv.T.shape), mv.T, py, "centre"), (np.zeros(mu.T.shape), mu.T, py, "face")):
                nf = (q_.shape[0] if per else q_.shape[0] - 1) if kind == "centre" else \
                    (q_.shape[0] if per else q_.shape[0] + 1)
                M = rng.standard_normal((nf,) + q_.shape[1:])
                qq = rng.standard_normal(q_.shape)
                _, inner = carry(qq, m_, M, None, 1.0 / n, per, kind, rate=True, return_inner=True)
                exp = _expected_carry(qq, m_, M, None, 1.0 / n, per, kind, True)
                got = carry(qq, m_, M, None, 1.0 / n, per, kind, rate=True)
                same = same and bool(np.allclose(got, exp, rtol=0, atol=1e-13))
            rows.append({"field": name, "px": px, "py": py, "uniform_cells": int(U.sum()), "equal": same})
            ok = ok and same
    moving = k09_moving()
    return {"rows": rows, "moving": moving, "pass": bool(ok and moving["pass"])}


def k09_moving(n=32, mutant=False):
    """One K-A step of path (i) on the drop carried by (0.5, 0.3): the sets the transport used against f^n's and
    f^{n+1}'s (they must differ for the check to mean something)."""
    from prototypes.mac_v3.ka import cv_masks, uniform_cells
    from prototypes.mac_v3.transport3 import Transport3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y0 import initial_fraction
    from cases.r0_shear import MU, RHO
    g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area")
    f = initial_fraction(n, "drop")
    u, v = np.full((n, n), 0.5), np.full((n, n), 0.3)
    T = Transport3(g, carry="KA")
    if mutant:                                             # K0-10 (1): the sets from f^{n+1}
        def hook(fn, masks):
            T2 = Transport3(g)
            f_next = T2.step(fn.copy(), u.copy(), v.copy(), u, v, 0.5 / n)[0]
            return cv_masks(uniform_cells(f_next, g.rho1, g.rho2, True, True), True, True)
        T.mask_hook = hook
    f1, _, _ = T.step(f.copy(), u.copy(), v.copy(), u, v, 0.5 / n)
    used = T._ka[:2]
    e_n = cv_masks(uniform_cells(f, g.rho1, g.rho2, True, True), True, True)
    e_n1 = cv_masks(uniform_cells(f1, g.rho1, g.rho2, True, True), True, True)
    differ = not (np.array_equal(e_n[0], e_n1[0]) and np.array_equal(e_n[1], e_n1[1]))
    eq_n = bool(np.array_equal(used[0], e_n[0]) and np.array_equal(used[1], e_n[1]))
    return {"sets_differ_n_n1": bool(differ), "used_equals_fn": eq_n, "pass": bool(differ and eq_n)}


# --- K0-10 -----------------------------------------------------------------------------------------------------------
def k010():
    import prototypes.mac_v3.ka as KA
    out = {}
    out["(1) sets from f^{n+1} -> K0-9"] = {"caught": not k09_moving(mutant=True)["pass"]}
    # (2) the predictor's rate the donor's with K-A's T -> K0-3 (Y0-10f with KA's T, donor rate)
    from prototypes.mac_v3 import y010f as Y
    o_i, o_ii = Y.path_i, Y.path_ii

    def pi(n, rho, walls=False, carry="donor"):
        g, AT, AC, T = o_i(n, rho, walls, carry="donor")
        T.carry = "KA"
        return g, AT, AC, T

    def pii(n, rho, px=True, py=True, carry="donor"):
        g, AT, AC, T = o_ii(n, rho, px, py, carry="donor")
        T.carry = "KA"
        return g, AT, AC, T
    Y.path_i, Y.path_ii = pi, pii
    try:
        out["(2) predictor donor with K-A's T -> K0-3"] = {"caught": not Y.y010f(carry="KA")["pass"]}
    finally:
        Y.path_i, Y.path_ii = o_i, o_ii
    # (3a), (3b), (4): the carry function changed -> K0-11 (and K0-4c)
    orig = KA.carry

    def swap(q, interior, M, Phi, h, per, kind, rate=False, stats=None, return_inner=False):
        r = orig(q, interior, M, Phi, h, per, kind, rate, stats, True)
        base = orig(q, np.zeros_like(interior), M, Phi, h, per, kind, rate)       # the donor values
        d = r[0] - base
        # rebuild delta with a, b swapped: recompute with q's differences exchanged via the formula's symmetry
        K_ = q.shape[0]
        iLL, iL, iR, iRR = KA._idx(kind, per, K_)
        qLL, _ = KA._take(q, iLL)
        qL, _ = KA._take(q, iL)
        qR, _ = KA._take(q, iR)
        qRR, _ = KA._take(q, iRR)
        pos = M > 0
        qG, qD, qU = np.where(pos, qL, qR), np.where(pos, qR, qL), np.where(pos, qLL, qRR)
        a, b = qD - qG, qG - qU
        C = 0.0 if rate else np.abs(Phi) / (h * h)
        dd = (2 * b + a) / 6 if rate else (1 - C) / 6 * ((2 - C) * b + (1 + C) * a)
        out_ = np.where(r[1], base + dd, base)
        _ = d
        return (out_, r[1]) if return_inner else out_

    def c0(q, interior, M, Phi, h, per, kind, rate=False, stats=None, return_inner=False):
        return orig(q, interior, M, None if Phi is None else 0.0 * Phi, h, per, kind, rate, stats, return_inner)

    def band(q, interior, M, Phi, h, per, kind, rate=False, stats=None, return_inner=False):
        return orig(q, np.ones_like(interior), M, Phi, h, per, kind, rate, stats, return_inner)
    for name, mut in (("(3a) a, b swapped", swap), ("(3b) C_e = 0", c0), ("(4) delta on the band faces", band)):
        KA.carry = mut
        try:
            r11 = k011()["pass"]
            r4c = k04c()["pass"] if name != "(4) delta on the band faces" else None
        finally:
            KA.carry = orig
        out[name + " -> K0-11"] = {"caught": not r11, "K0-4c_caught": (None if r4c is None else not r4c)}
    # (4) also against K0-6 (Y7), written as it comes
    KA.carry = band
    try:
        r6 = k06()
    finally:
        KA.carry = orig
    out["(4) delta on the band faces -> K0-6 (as it comes)"] = {"caught": not r6["pass"], "detail": r6}
    out["pass"] = bool(all(v["caught"] for k, v in out.items() if isinstance(v, dict) and "as it comes" not in k))
    return out


# --- K0-6 / K0-7 (b) -------------------------------------------------------------------------------------------------
def k06():
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.stage1 import y7_run
    rows = []
    with default_ka():
        for ratio in (1e3, 1e6):
            for ic in ("L", "S"):
                r = y7_run(ratio=ratio, ic=ic)
                M = (1.0 * 16 + (1.0 / ratio) * 48) / 64          # the total cell mass of the band field (U_ref 1)
                rows.append({"ratio": ratio, "ic": ic, "status": r["status"], "r_max": r["r_max"],
                             "r_step1": r["r_step1"], "P": r["P"], "margin_min": r["margin_min"], "W_min": r["W_min"],
                             "momentum_rel": r["momentum_diff_max"] / M})
    ok6 = all(x["status"] == "DONE" and x["r_max"] <= 1 + 1e-6 and x["margin_min"] >= 0 and x["W_min"] >= 0
              for x in rows)
    ok7 = all(x["momentum_rel"] <= 1e-9 for x in rows)
    return {"rows": rows, "pass": bool(ok6), "K0-7b_pass": bool(ok7)}


# --- K0-1, K0-2, K0-3, K0-5 -----------------------------------------------------------------------------------------
def k01():
    import gzip
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y07_compare
    recs = {}
    for k in range(1, 5):
        with gzip.open("docs/figures/mac_v2_main.part%d.json.gz" % k) as fh:
            recs.update(json.load(fh)["runs"])
    with default_ka():
        rows = [{k: v for k, v in y07_compare(recs, n).items() if k not in ("v3_errors", "v2_errors")} for n in (32, 64)]
    return {"rows": rows, "pass": all(r["pass"] for r in rows)}


def k02():
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y06
    with default_ka():
        rows = [y06(n, sh) for sh in ("drop", (1, 1), (1, 2)) for n in (32, 64)]
    return {"rows": rows, "pass": all(r["pass"] for r in rows)}


def k03():
    from prototypes.mac_v3.y010f import y010f
    r = y010f(carry="KA")
    return {"pass": r["pass"], "extrap_max": max(x["extrap_rel"] for x in r["rows"]),
            "ratio_range": [min(x["ratio"] for x in r["rows"]), max(x["ratio"] for x in r["rows"])], "rows": r["rows"],
            "drop_record": r["drop_record"]}


def k05():
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y011
    with default_ka():
        return {p: y011(path=p) for p in ("i", "ii")}


# --- K0-8 ------------------------------------------------------------------------------------------------------------
def _strip(x, drop=("seconds", "commit", "step_seconds_mean", "poisson_seconds", "inner_seconds")):
    if isinstance(x, dict):
        return {k: _strip(v, drop) for k, v in x.items() if k not in drop}
    if isinstance(x, list):
        return [_strip(v, drop) for v in x]
    return x


def k08(stage0_new):
    with open("docs/figures/mac_v3_stage0.json") as fh:
        old = json.load(fh)
    same0 = _strip(old) == _strip(stage0_new)
    from prototypes.mac_v3 import stage1 as S
    with open("docs/figures/mac_v3_stage1_rerun.json") as fh:
        rec1 = json.load(fh)["runs"]
    rows = {}
    for row, key, kw in [j for j in S.jobs() if (j[0], j[1]) in (("Y4", "drop_hf_U"), ("Y5", "n12_still_n32_dtn0.125"),
                                                                    ("Y7", "ratio1000_L"))]:
        r = getattr(S, S.RUNNERS[row])(**kw)
        r = r[0] if isinstance(r, tuple) else r
        r.update(key=key, kwargs=kw)
        r = json.loads(json.dumps(r, default=float))
        rows[key] = _strip(r) == _strip(rec1["%s_%s" % (row, key)])
    return {"stage0_equal": bool(same0), "stage1_equal": rows, "pass": bool(same0 and all(rows.values()))}


def main(out, part):
    from concurrent.futures import ProcessPoolExecutor
    res = {"part": part}
    t0 = time.time()
    if part == "fast":
        for name, fn in (("K0-11", k011), ("K0-4c", k04c), ("K0-9", k09), ("K0-4a", k04a), ("K0-3", k03),
                         ("K0-7a", k07a), ("K0-1", k01), ("K0-2", k02), ("K0-5", k05), ("K0-6", k06), ("K0-10", k010)):
            res[name] = fn()
            print("row=%s pass=%s %.0fs" % (name, res[name].get("pass") if isinstance(res[name], dict) else None,
                                            time.time() - t0), flush=True)
    elif part == "k04b":
        jobs = [(p, n, k, c) for p in ("i", "ii") for n in (32, 64, 128) for k in (6, 7, 8) for c in ("KA", "donor")]
        jobs.sort(key=lambda a: -(a[1] ** 2) * 2 ** a[2])
        fields = {}
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
            for a, uv in ex.map(_y011_job, jobs):
                fields[a] = uv
                print("run=%s" % (a,), flush=True)
        res["K0-4b"] = k04b(fields)
        print("row=K0-4b pass=%s" % res["K0-4b"]["pass"], flush=True)
    elif part == "k08":
        with open(sys.argv[3]) as fh:
            res["K0-8"] = k08(json.load(fh))
        print("row=K0-8 pass=%s" % res["K0-8"]["pass"], flush=True)
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False, default=float)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
