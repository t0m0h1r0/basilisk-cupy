"""#513 12.4 (M28-2; F on #513: a diagnosis): the prototype's projection (prototypes/mac_v3/grid3.py, the coupled stage
StageSolver3 of S1Box with no viscosity) with its coefficient replaced by D's FORM V (the variational corner form that
imposes the jump conditions, design/482_19 12.1), run IN TIME on the smallest configuration, to see whether the interior
order goes from 1 to 2. Fixed and pushed BEFORE the run.

Configuration (10.5's M27-1): periodic [0, 1)^2, a static circle (centre (0.5137, 0.4929), radius 1/4, the heavy phase
  inside, rho_h = 1, rho_l = 1 / ratio), the fluid at rest, the manufactured body acceleration a = rho^-1 grad p_m
  (p_m = g(theta) Q(r), D's circle_F: copied below from design/checks/482_27_position_order.py at 961ce5f). The exact
  solution is u = 0 at all times. The interface is carried by the prototype (S1Box's transport, the u it produces).
Integrator: S1Box (Grid3, periodic, advect=True, carry donor, form plain): the predictor and the two SDIRK2 corrections,
  each a coupled stage U = r + tau a_face - tau B G p, D U = 0, with the force density given so that the stage adds
  exactly tau a_face (a_face = D's circle_face_F: the edge averages of a).
Forms of B (the face flux from the face differences):
  "cur"  the prototype's coefficient: B = diag(V / face_mass) (StageSolver3 unchanged);
  "V"    form V (12.1): per corner of each cell, R from the corner normal n and the segment densities rho_x, rho_y;
         M = R^-T diag(rho_a, beta_a) R^-1 (rho_a, beta_a from the quarter-cell area fraction); a face's flux = 1/4 of the
         sum of the 4 corners' contributions. Symmetric, semi-definite. The geometry from the PLIC lines of the
         current f (basilisk_cupy's reconstruction): the corner normal = the cell's PLIC normal if the cell is cut,
         else the mean of the cut neighbours' across the corner's two faces (no cut neighbour: the corner is pure and
         M = beta I whatever n); the segment fractions and the quarter-cell fractions from rectangle_fraction.
  "A"    the area-only tensor (12.0 3): M = (1/rho_a) n n^T + beta_a s s^T -- the known first-order control.
  The stage's pressure equation D B G p = D U* / tau is solved by conjugate gradients preconditioned by the prototype's
  multigrid Poisson solve with the "cur" coefficient (stop: h max|D U| <= tol, as StageSolver).
Runs: N = 64, 128, 256; dt = T / m with m = N / 4 (dt N fixed); T = 1 / sqrt(max |a|) (10.5: "T = L / |f|^(1/2)").
  Configurations: "cur" ratio 1e3, "V" ratio 1e3, and the two controls on the same path: "cur" ratio 1 (the answer
  known: second order -- no jump), "A" ratio 1e3 (known: first order, 12.0 3). 12 runs.
Tool rows (read first; any not as stated -> "読めない：道具を先に"):
  (T1) every run DONE, the steps m, the end time m dt = T to 1e-12, all fields finite (the time record, the dossier);
  (T2) the stage solver with B = "cur" through this module's PCG equals StageSolver3.solve to 1e-9 relative (one stage,
       N = 32, ratio 1e3);
  (T3) form V's operator is symmetric (|<psi, L phi> - <phi, L psi>| <= 1e-10 |...|) and negative semi-definite on
       random fields; with ratio 1 it equals the "cur" operator to 1e-12;
  (C+) the control "cur" ratio 1: interior order (128 -> 256, at T) >= 1.7;
  (C-) the control "A" ratio 1e3: interior order (128 -> 256, at T) <= 1.5.
Reading (12.4's table, its lines as fixed; the order = log2(e(128) / e(256)) of e = the interior max |u| (faces at a
  physical distance >= 1/16 from the circle) at time T; the 64 -> 128 order and the time T/2 are written beside):
    "cur" <= 1.5 and "V" >= 1.7            -> "形 V で上限が除ける"
    "cur" <= 1.5 and "V" <= 1.5            -> "除けない（PLIC の幾何の精度か、時間発展の別の誤差。静的な確かめに戻る）"
    "cur" >= 1.7                           -> "当たらない（静的な模型と違う。機構を調べる）"
    otherwise                              -> "読めない（格子を 1 つ足す。1 回だけ）"
  Also recorded (12.3 1-2): the kinetic energy with the diagonal (face) mass sum (1/2) m_f u^2 and the momentum
  sum m_f u at T/2 and T.
Usage: python -m prototypes.mac_v3.m28_2 <outdir> <out.json>
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from prototypes.mac_v3.grid3 import Grid3, S1Box, StageSolver3, plic

# ---- D's manufactured circle (design/checks/482_27_position_order.py at 961ce5f, CMODE "both", NG 8) -------------
CX, CY, RC = 0.5 + 0.0137, 0.5 - 0.0071, 0.25
R0, R1 = 0.1, 0.4
GX, GW = np.polynomial.legendre.leggauss(8)
GX, GW = 0.5 * (GX + 1.0), 0.5 * GW
GX16, GW16 = np.polynomial.legendre.leggauss(16)
GX16, GW16 = 0.5 * (GX16 + 1.0), 0.5 * GW16
_SSTAR = {}


def _bump(sig):
    return np.where((sig > 0.0) & (sig < 1.0), np.sin(np.pi * np.clip(sig, 0.0, 1.0)) ** 4, 0.0)


def _cq(r, ratio):
    sg = (r - R0) / (R1 - R0)
    if ratio not in _SSTAR:
        num = den = 0.0
        for a, b, w in ((R0, RC, 1.0), (RC, R1, 1.0 / ratio)):
            rr = a + (b - a) * GX16
            ss = (rr - R0) / (R1 - R0)
            num += w * (b - a) * float((GW16 * _bump(ss) * ss).sum())
            den += w * (b - a) * float((GW16 * _bump(ss)).sum())
        _SSTAR[ratio] = num / den
    return _bump(sg) * (sg - _SSTAR[ratio])


def _cQ(r, ratio):
    r = np.clip(r, R0, R1)
    out = np.zeros_like(r)
    for a, b in ((R0, 0.2), (0.2, RC), (RC, 0.3), (0.3, R1)):
        w = 1.0 if b <= RC else 1.0 / ratio
        top = np.clip(r, a, b)
        acc = np.zeros_like(r)
        for gx, gw in zip(GX16, GW16):
            acc += gw * _cq(a + (top - a) * gx, ratio)
        out += w * (top - a) * acc
    return out


def circle_F(x, y, ratio):
    dx, dy = x - CX, y - CY
    r = np.maximum(np.hypot(dx, dy), 1e-12)
    rho = np.where(r < RC, 1.0, 1.0 / ratio)
    c2, s2 = (dx * dx - dy * dy) / r ** 2, 2.0 * dx * dy / r ** 2
    g, dg = 1.0 + 0.5 * c2, -s2
    fr = g * _cq(r, ratio)
    ft = dg * _cQ(r, ratio) / (rho * r)
    return (fr * dx - ft * dy) / r, (fr * dy + ft * dx) / r


def circle_face_F(n, ratio):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    out = []
    for comp in (0, 1):
        if comp == 0:
            D, s0, c0 = RC ** 2 - (X - CX) ** 2, Y, CY
        else:
            D, s0, c0 = RC ** 2 - (Y - CY) ** 2, X, CX
        rt = np.sqrt(np.maximum(D, 0.0))
        t1 = np.where(D > 0.0, np.clip((c0 - rt - s0) / h, 0.0, 1.0), 0.0)
        t2 = np.where(D > 0.0, np.clip((c0 + rt - s0) / h, 0.0, 1.0), 0.0)
        acc = np.zeros_like(X)
        for ta, tb in ((np.zeros_like(t1), t1), (t1, t2), (t2, np.ones_like(t1))):
            for gx, gw in zip(GX, GW):
                t = ta + (tb - ta) * gx
                xx, yy = (X, Y + h * t) if comp == 0 else (X + h * t, Y)
                acc += gw * (tb - ta) * circle_F(xx, yy, ratio)[comp]
        out.append(acc)
    return out


def _G(t):
    t = np.clip(t, -RC, RC)
    return 0.5 * (t * np.sqrt(RC * RC - t * t) + RC * RC * np.arcsin(t / RC))


def circle_area(x0, y0, wx, wy):
    x1, y1 = x0 + wx, y0 + wy
    cand = [x0, x1, CX - RC + 0.0 * x0, CX + RC + 0.0 * x0]
    for yy in (y0, y1):
        d = RC * RC - (yy - CY) ** 2
        rt = np.sqrt(np.maximum(d, 0.0))
        cand += [np.where(d > 0.0, CX - rt, x0), np.where(d > 0.0, CX + rt, x0)]
    xs = np.sort(np.clip(np.stack(cand, axis=-1), x0[..., None], x1[..., None]), axis=-1)
    area = np.zeros_like(x0)
    for k in range(xs.shape[-1] - 1):
        a, b = xs[..., k], xs[..., k + 1]
        tm = 0.5 * (a + b) - CX
        sm = np.sqrt(np.maximum(RC * RC - tm * tm, 0.0))
        top, bot = CY + sm, CY - sm
        dG = _G(b - CX) - _G(a - CX)
        tp = np.where(top >= y1, y1 * (b - a), CY * (b - a) + dG)
        bp = np.where(bot <= y0, y0 * (b - a), CY * (b - a) - dG)
        live = (np.abs(tm) < RC) & (top > y0) & (bot < y1) & (b > a)
        area += np.where(live, tp - bp, 0.0)
    return area


def circle_dist(n):
    """The faces' physical distance to the circle (u faces at (X, Y + h/2), v faces at (X + h/2, Y))."""
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    return [np.abs(np.hypot(X - CX, Y + 0.5 * h - CY) - RC), np.abs(np.hypot(X + 0.5 * h - CX, Y - CY) - RC)]


def initial_fraction(n):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    return circle_area(X, Y, h + 0.0 * X, h + 0.0 * X) / h ** 2


# ---- form V / A from the PLIC lines ---------------------------------------------------------------------------------
def _frac_rect(f, nx, ny, al, ax, ay, bx, by):
    """The heavy fraction of the rectangle [a, b] (cell coordinates in [-1/2, 1/2]) of each cell: f where the cell is
    pure, else the PLIC line's (basilisk_cupy rectangle_fraction; a zero width gives the segment's fraction)."""
    from basilisk_cupy.interface.geometry import rectangle_fraction
    cut = (f > 1e-12) & (f < 1 - 1e-12)
    snx = np.where(cut, nx, 1.0)
    r = rectangle_fraction(snx, np.where(cut, ny, 0.0), np.where(cut, al, 0.0), ax, ay, bx, by)
    return np.where(cut, np.clip(r, 0.0, 1.0), np.where(f >= 0.5, 1.0, 0.0))


def corner_tensors(g, f, form):
    """M[sx][sy] = (Mxx, Mxy, Myx, Myy) per cell, for the corner (sx, sy) (0: the low side, 1: the high side)."""
    nx, ny, al = (np.asarray(a) for a in plic(g, np.clip(f, 0.0, 1.0)))
    cut = (f > 1e-12) & (f < 1 - 1e-12)
    nn = np.maximum(np.hypot(nx, ny), 1e-300)
    ux, uy = np.where(cut, nx / nn, 0.0), np.where(cut, ny / nn, 0.0)      # unit normals of the cut cells
    r1, r2 = g.rho1, g.rho2
    rho_of = lambda c: c * r1 + (1.0 - c) * r2                              # noqa: E731
    beta_of = lambda c: c / r1 + (1.0 - c) / r2                              # noqa: E731
    M = [[None, None], [None, None]]
    for sx in (0, 1):
        for sy in (0, 1):
            ox, oy = (-1 if sx == 0 else 1), (-1 if sy == 0 else 1)      # the neighbour across the corner's x / y face
            # the corner normal: the cell's if cut, else the mean of the cut neighbours' (x, y, diagonal)
            cx_ = np.roll(ux, -ox, 0), np.roll(uy, -ox, 0)
            cy_ = np.roll(ux, -oy, 1), np.roll(uy, -oy, 1)
            cd_ = np.roll(np.roll(ux, -ox, 0), -oy, 1), np.roll(np.roll(uy, -ox, 0), -oy, 1)
            sxn = cx_[0] + cy_[0] + cd_[0]
            syn = cx_[1] + cy_[1] + cd_[1]
            px = np.where(cut, ux, sxn)
            py = np.where(cut, uy, syn)
            pn = np.hypot(px, py)
            have = pn > 1e-14
            cnx = np.where(have, px / np.where(have, pn, 1.0), 1.0)
            cny = np.where(have, py / np.where(have, pn, 1.0), 0.0)
            # the quarter-cell fraction
            qa = _frac_rect(f, nx, ny, al, -0.5 + 0.5 * sx, -0.5 + 0.5 * sy, 0.5 * sx, 0.5 * sy)
            ra, ba = rho_of(qa), beta_of(qa)
            if form == "A":
                M[sx][sy] = (cnx * cnx / ra + cny * cny * ba, cnx * cny * (1.0 / ra - ba),
                             cnx * cny * (1.0 / ra - ba), cny * cny / ra + cnx * cnx * ba)
                continue
            # the segment fractions: x -- the cell's half [sx - 1/2 .. ] at y = 0 and the x-neighbour's facing half
            own_x = _frac_rect(f, nx, ny, al, min(0.0, sx - 0.5), 0.0, max(0.0, sx - 0.5), 0.0)
            nb_x = np.roll(_frac_rect(f, nx, ny, al, min(0.0, 0.5 - sx), 0.0, max(0.0, 0.5 - sx), 0.0), -ox, 0)
            own_y = _frac_rect(f, nx, ny, al, 0.0, min(0.0, sy - 0.5), 0.0, max(0.0, sy - 0.5))
            nb_y = np.roll(_frac_rect(f, nx, ny, al, 0.0, min(0.0, 0.5 - sy), 0.0, max(0.0, 0.5 - sy)), -oy, 1)
            rx, ry = rho_of(0.5 * (own_x + nb_x)), rho_of(0.5 * (own_y + nb_y))
            det = cnx * cnx * rx + cny * cny * ry
            q11, q12, q21, q22 = cnx / det, cny / det, -cny * ry / det, cnx * rx / det
            M[sx][sy] = (ra * q11 * q11 + ba * q21 * q21, ra * q11 * q12 + ba * q21 * q22,
                         ra * q11 * q12 + ba * q21 * q22, ra * q12 * q12 + ba * q22 * q22)
    return M


def apply_B(M, gu, gv):
    """The face fluxes from the face differences: Fu[i + sx, j] += 1/4 (Mxx gx + Mxy gy), Fv[i, j + sy] += ..."""
    Fu, Fv = np.zeros_like(gu), np.zeros_like(gv)
    for sx in (0, 1):
        for sy in (0, 1):
            mxx, mxy, myx, myy = M[sx][sy]
            gx, gy = np.roll(gu, -sx, 0), np.roll(gv, -sy, 1)
            Fu += np.roll(0.25 * (mxx * gx + mxy * gy), sx, 0)
            Fv += np.roll(0.25 * (myx * gx + myy * gy), sy, 1)
    return Fu, Fv


class StageSolverB(StageSolver3):
    """The inviscid coupled stage with the projection's coefficient B of a form ("cur": the diagonal V / face_mass,
    as StageSolver3; "V" / "A": the corner tensors). U = r + tau V F / m_f - tau B G p, D U = 0, by PCG on p with the
    prototype's multigrid Poisson solve ("cur" coefficient) as the preconditioner."""

    def __init__(self, g, tol, form):
        super().__init__(g, tol)
        self.form = form
        self._M = (None, None)

    def _tensors(self, f):
        key = f.tobytes()
        if self._M[0] != key:
            self._M = (key, corner_tensors(self.g, f, self.form))
        return self._M[1]

    def B(self, f, gu, gv):
        if self.form == "cur":
            mu_, mv = self.g.face_mass(f)
            return self.g.V / mu_ * gu, self.g.V / mv * gv
        return apply_B(self._tensors(f), gu, gv)

    def solve(self, ru, rv, f, tau, force_u=None, force_v=None, uref=1.0, explicit_force=False):
        g = self.g
        mu_, mv = g.face_mass(f)
        fu = np.zeros_like(ru) if force_u is None else force_u
        fv = np.zeros_like(rv) if force_v is None else force_v
        us, vs = ru + tau * g.V * fu / mu_, rv + tau * g.V * fv / mv
        cu, cv = tau * g.V / mu_, tau * g.V / mv

        def L(p):
            bu, bv = self.B(f, *g.grad(p))
            return g.div(tau * bu, tau * bv)

        b = g.div(us, vs)
        b = b - b.mean()
        p = np.zeros_like(b)
        r = b.copy()
        prec = lambda q: g.poisson(cu, cv, q, 1e-8 * max(float(np.abs(q).max()), 1e-300))   # noqa: E731
        z = prec(r)
        d = z.copy()
        rz = float((r * z).sum())
        it = 0
        while True:
            bu, bv = self.B(f, *g.grad(p))
            u, v = us - tau * bu, vs - tau * bv
            if g.h * float(np.abs(g.div(u, v)).max()) <= self.tol * uref or it >= self.maxit:
                break
            q = L(d)
            den = float((d * q).sum())
            if not (np.isfinite(den) and den != 0.0):
                raise RuntimeError("stage PCG broke down")
            al = rz / den
            p = p + al * d
            r = r - al * q
            r -= r.mean()
            z = prec(r)
            rz2 = float((r * z).sum())
            d = z + (rz2 / rz) * d
            rz = rz2
            it += 1
        g.stats["stage_outer"].append(it)
        if it >= self.maxit:
            raise RuntimeError("stage PCG did not converge: h max|D U| = %.3e" % (g.h * np.abs(g.div(u, v)).max()))
        return u, v, p


# ---- the runs ------------------------------------------------------------------------------------------------------
def t_end(ratio):
    a = circle_face_F(256, ratio)
    return 1.0 / math.sqrt(max(float(np.abs(a[0]).max()), float(np.abs(a[1]).max())))


def run(n, ratio, form, tol=1e-10):
    from prototypes import dossier as DS
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
    a_u, a_v = circle_face_F(n, ratio)

    def force(t, f):                                       # the stage adds exactly tau a_face
        mu_, mv = g.face_mass(f)
        return a_u * mu_ / g.V, a_v * mv / g.V

    I = S1Box(g, force=force, tol=tol, uref=1.0, advect=True)
    if form != "plain-cur":
        I.S = StageSolverB(g, tol, form)
    T = t_end(ratio)
    m = n // 4
    dt = T / m
    f = initial_fraction(n)
    u, v = g.zeros()
    dist = circle_dist(n)
    rec = {}
    taken = 0
    for k in range(m):
        f, u, v = I.step(f, u, v, k * dt, dt)
        taken = k + 1
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            break
        if taken in (m // 2, m):
            mu_, mv = g.face_mass(f)
            rec["T/2" if taken == m // 2 else "T"] = {
                "interior_max": float(max(np.abs(u)[dist[0] >= 1.0 / 16].max(), np.abs(v)[dist[1] >= 1.0 / 16].max())),
                "max": float(max(np.abs(u).max(), np.abs(v).max())),
                "energy_diag_mass": float(0.5 * ((mu_ * u * u).sum() + (mv * v * v).sum())),
                "momentum": [float((mu_ * u).sum()), float((mv * v).sum())]}
    finite = bool(np.isfinite(u).all() and np.isfinite(v).all())
    status = "DONE" if (taken == m and finite) else "NONFINITE"
    tr = {"steps": taken, "dt": dt, "t0": 0.0, "measure_steps": [m // 2]}
    sch = DS.scheme_of(I)
    sch["projection_form"] = form
    dossier = DS.make(tr, {"case": "M28-2", "N": n, "ratio": ratio, "tol": tol, "m_over_N": 0.25,
                           "initial": "exact circle fractions"}, sch,
                      {"unconverged": 0, "status": status, "finite": finite, "warnings": 0})
    return {"n": n, "ratio": ratio, "form": form, "T": T, "m": m, "dt": dt, "status": status, "steps": taken,
            "t_end_error": abs(taken * dt - T), "records": rec, "dossier": dossier,
            "stage_outer_mean": float(np.mean(g.stats["stage_outer"])) if g.stats["stage_outer"] else None}


CONFIGS = (("cur", 1e3), ("V", 1e3), ("cur", 1.0), ("A", 1e3))
NS = (64, 128, 256)


def _name(form, ratio, n):
    return "%s_r%g_n%d" % (form, ratio, n)


def _do(a):
    outdir, (form, ratio, n) = a
    p = os.path.join(outdir, _name(form, ratio, n) + ".json")
    if os.path.exists(p):
        return p
    t0 = time.time()
    r = run(n, ratio, form)
    r["seconds"] = time.time() - t0
    json.dump(r, open(p + ".tmp", "w"), default=float)
    os.replace(p + ".tmp", p)
    print("run=%s %s %.0fs" % (_name(form, ratio, n), r["status"], r["seconds"]), flush=True)
    return p


def tools():
    """T2 and T3 (cheap, before the runs)."""
    out = {}
    n, ratio = 32, 1e3
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
    f = initial_fraction(n)
    rng = np.random.default_rng(3)
    ru, rv = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    fu, fv = circle_face_F(n, ratio)
    mu_, mv = g.face_mass(f)
    F = (fu * mu_ / g.V, fv * mv / g.V)
    u0, v0, _ = StageSolver3(g, 1e-12).solve(ru, rv, f, 0.01, *F)
    u1, v1, _ = StageSolverB(g, 1e-12, "cur").solve(ru, rv, f, 0.01, *F)
    d = float(max(np.abs(u1 - u0).max(), np.abs(v1 - v0).max()) / max(np.abs(u0).max(), np.abs(v0).max()))
    out["T2"] = {"rel_diff": d, "ok": d <= 1e-9}
    S = StageSolverB(g, 1e-12, "V")
    L = lambda p: g.div(*S.B(f, *g.grad(p)))                    # noqa: E731
    ph, ps = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    a1, a2 = float((ps * L(ph)).sum()), float((ph * L(ps)).sum())
    sym = abs(a1 - a2) / max(abs(a1), abs(a2))
    semi = max(float((x * L(x)).sum()) for x in (ph, ps, rng.standard_normal((n, n))))
    g1 = Grid3(n, True, True, rho=(1.0, 1.0))
    S1, C1 = StageSolverB(g1, 1e-12, "V"), StageSolverB(g1, 1e-12, "cur")
    e1 = float(max(np.abs(np.array(S1.B(f, *g1.grad(ph))) - np.array(C1.B(f, *g1.grad(ph)))).max(), 0.0))
    out["T3"] = {"symmetry": sym, "max_quadratic_form": semi, "ratio1_diff": e1,
                 "ok": sym <= 1e-10 and semi <= 1e-12 * abs(a1) and e1 <= 1e-12}
    return out


def order(e1, e2):
    return math.log2(e1 / e2) if e1 > 0 and e2 > 0 else None


def read(outdir, tool):
    R = {}
    for form, ratio in CONFIGS:
        for n in NS:
            p = os.path.join(outdir, _name(form, ratio, n) + ".json")
            R[(form, ratio, n)] = json.load(open(p)) if os.path.exists(p) else None
    res = {"tools": tool, "missing": [_name(*k[:2], k[2]) for k, v in R.items() if v is None]}
    t1 = all(v is not None and v["status"] == "DONE" and v["t_end_error"] <= 1e-12 for v in R.values())
    res["tools"]["T1"] = {"ok": t1}
    ords = {}
    for form, ratio in CONFIGS:
        e = {n: (R[(form, ratio, n)] or {}).get("records", {}) for n in NS}
        get = lambda n, t: (e[n].get(t) or {}).get("interior_max")             # noqa: E731
        ords["%s_r%g" % (form, ratio)] = {
            t: {"errors": [get(n, t) for n in NS],
                "order_64_128": order(get(64, t), get(128, t)) if get(64, t) and get(128, t) else None,
                "order_128_256": order(get(128, t), get(256, t)) if get(128, t) and get(256, t) else None}
            for t in ("T/2", "T")}
    res["orders"] = ords
    o = lambda key: ords[key]["T"]["order_128_256"]                             # noqa: E731
    cp, cm = o("cur_r1"), o("A_r1000")
    res["controls"] = {"C+": {"order": cp, "ok": cp is not None and cp >= 1.7},
                       "C-": {"order": cm, "ok": cm is not None and cm <= 1.5}}
    tools_ok = t1 and tool["T2"]["ok"] and tool["T3"]["ok"] and res["controls"]["C+"]["ok"] and res["controls"]["C-"]["ok"]
    oc, ov = o("cur_r1000"), o("V_r1000")
    if not tools_ok or oc is None or ov is None:
        res["word"] = "読めない：道具を先に"
    elif oc <= 1.5 and ov >= 1.7:
        res["word"] = "形 V で上限が除ける"
    elif oc <= 1.5 and ov <= 1.5:
        res["word"] = "除けない（PLIC の幾何の精度か、時間発展の別の誤差。静的な確かめに戻る）"
    elif oc >= 1.7:
        res["word"] = "当たらない（静的な模型と違う。機構を調べる）"
    else:
        res["word"] = "読めない（格子を 1 つ足す。1 回だけ）"
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    tool = tools()
    print("tools", json.dumps(tool, default=float), flush=True)
    jobs = sorted([(outdir, (form, ratio, n)) for form, ratio in CONFIGS for n in NS], key=lambda a: -a[1][2])
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir, tool)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({"word": res["word"], "controls": res["controls"],
                                    "cur": res["orders"]["cur_r1000"]["T"], "V": res["orders"]["V_r1000"]["T"]},
                                   ensure_ascii=False, default=float), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
