"""#145 F / #482 7482393930 (D's order 134): the single-phase, periodic, NONLINEAR advection run (the advecting field is
the solution itself) -- D's #518 sec. 100 (head e0f79be, not yet reviewed). The operators are those of the steady
advecting-field run (prototypes/g1/advect_steady: delta = D0 T6 and iota through the gate, "CCD から導いた作用素"; the
viscosity the library's CCD D2, "CCD"); point values; the forms N_s (main) and N_c (control); the four time forms of
86.1 (a). The one difference: N(U)U with U the stage value.

Stage equation (all forms): U + c [sT N(U)U - sV nu L U] + c G p = r, D U = 0, sum p = 0 -- solved by Newton's method
(Jacobian I + c [sT (N(U) + B(U)) - sV nu L], B(U) F = N(F) U), stopped at |dU| <= 1e-13 (1 + |U|) (D 100.1).
A's way: sparse matrices (scipy.sparse, the 1-D operators kron'ed) and a sparse LU per Newton step (D's script uses
dense matrices). The roundoff rows' lines through prototypes/roundline (F #482 7482393930).
Manufactured solution (D 100.1): u = 1 + a1 sin(Kx+0.7) cos(Ky+0.3) + a2 cos(Ky-0.4), v = 0.5 - a1 cos(Kx+0.7)
sin(Ky+0.3) + b2 sin(Kx+1.1), a1 = 0.6 e^-t, a2 = 0.3 cos 3t, b2 = 0.3 sin(3t + 0.5), p = 0, f = u_t + (u.grad)u -
nu Lap u; nu = 0.05, T = 0.25; the initial value = the points at t = 0, projected once.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prototypes import roundline as RL
from prototypes.g1 import advect_steady as AS

KW, NU, T_END, GAM = AS.KW, AS.NU, AS.T_END, AS.GAM
U0, V0, A1, A2, B2, OM, PB = 1.0, 0.5, 0.6, 0.3, 0.3, 3.0, 0.5
FORMS = ("S-a", "S-b", "A1m", "A3")
NEWTON_TOL = 1e-13                                  # the update size (2-norm, relative to 1 + |U|): needed, not enough
RES_TOL = 1e-11                                     # user 77 / F #482: the stage equation's residual (see NL.solve)
DIV_TOL = 1e-11                                     # the constraint's residual h |D U| (see NL.solve)
STALL_ITS = 12                                      # no new best residual in this many iterations: stagnation
#   (longer than the Jacobian refresh interval CHORD_REFRESH = 8; measured: every solve of the N = 12 rows converged
#   in <= 13 iterations with no stagnation raised)
MAX_ITS = 80
CHORD_REFRESH = 8                                   # a new Jacobian every 8 iterations of a stage (A's way; D: Newton)


# ---------------------------------------------------------------- the manufactured solution
def sol(x, y, t, nu=NU):
    """(u, v, f_u, f_v) at the points (x, y), time t (the analytic expressions of D 100.1)."""
    a1, d1 = A1 * math.exp(-t), -A1 * math.exp(-t)
    a2, d2 = A2 * math.cos(OM * t), -A2 * OM * math.sin(OM * t)
    b2, db = B2 * math.sin(OM * t + PB), B2 * OM * math.cos(OM * t + PB)
    sx, cx, sy, cy = np.sin(KW * x + 0.7), np.cos(KW * x + 0.7), np.sin(KW * y + 0.3), np.cos(KW * y + 0.3)
    c2, s2, s3, c3 = np.cos(KW * y - 0.4), np.sin(KW * y - 0.4), np.sin(KW * x + 1.1), np.cos(KW * x + 1.1)
    u = U0 + a1 * sx * cy + a2 * c2
    v = V0 - a1 * cx * sy + b2 * s3
    ut, vt = d1 * sx * cy + d2 * c2, -d1 * cx * sy + db * s3
    ux, uy = a1 * KW * cx * cy, -a1 * KW * sx * sy - a2 * KW * s2
    vx, vy = a1 * KW * sx * sy + b2 * KW * c3, -a1 * KW * cx * cy
    lu, lv = -2 * KW * KW * a1 * sx * cy - KW * KW * a2 * c2, 2 * KW * KW * a1 * cx * sy - KW * KW * b2 * s3
    return u, v, ut + u * ux + v * uy - nu * lu, vt + u * vx + v * vy - nu * lv


def exact(n, t):
    xu, yu, xv, yv = AS.pts(n)
    return np.concatenate([sol(xu, yu, t)[0].ravel(), sol(xv, yv, t)[1].ravel()])


def force(n, t, nu=NU):
    xu, yu, xv, yv = AS.pts(n)
    return np.concatenate([sol(xu, yu, t, nu)[2].ravel(), sol(xv, yv, t, nu)[3].ravel()])


# ---------------------------------------------------------------- sparse operators
_SOPS = {}


def sops(n):
    """advect_steady.ops (the gate's calls) as sparse matrices."""
    if n not in _SOPS:
        O = AS.ops(n)
        S = {k: sp.csr_matrix(np.where(np.abs(O[k]) > 0.0, O[k], 0.0))
             for k in ("Dxvc", "Dxcv", "Ixc", "Ixv", "Dyvc", "Dycv", "Iyc", "Iyv", "L", "D", "G")}
        S["n"] = n
        _SOPS[n] = S
    return _SOPS[n]


def adv_sp(O, F, form):
    """N(F) as a sparse matrix (advect_steady.adv's terms)."""
    m = O["n"] ** 2
    Fu, Fv = F[:m], F[m:]
    fxc, fyn, fxn, fyc = O["Ixc"] @ Fu, O["Ixv"] @ Fv, O["Iyv"] @ Fu, O["Iyc"] @ Fv
    dg = sp.diags
    uu = vv = sp.csr_matrix((m, m))
    if form in ("c", "s"):
        uu = uu + O["Dxcv"] @ dg(fxc) @ O["Ixc"] + O["Dyvc"] @ dg(fyn) @ O["Iyv"]
        vv = vv + O["Dxvc"] @ dg(fxn) @ O["Ixv"] + O["Dycv"] @ dg(fyc) @ O["Iyc"]
    if form in ("a", "s"):
        uu = uu + O["Ixv"] @ dg(fxc) @ O["Dxvc"] + O["Iyc"] @ dg(fyn) @ O["Dycv"]
        vv = vv + O["Ixc"] @ dg(fxn) @ O["Dxcv"] + O["Iyv"] @ dg(fyc) @ O["Dyvc"]
    out = sp.block_diag([uu, vv], format="csr")
    return 0.5 * out if form == "s" else out


def bmat_sp(O, q, form):
    """B(q) with N(F) q = B(q) F (linear in the advecting field F)."""
    m = O["n"] ** 2
    qu, qv = q[:m], q[m:]
    dg = sp.diags
    uu = uv = vu = vv = sp.csr_matrix((m, m))
    if form in ("c", "s"):
        uu = uu + O["Dxcv"] @ dg(O["Ixc"] @ qu) @ O["Ixc"]
        uv = uv + O["Dyvc"] @ dg(O["Iyv"] @ qu) @ O["Ixv"]
        vu = vu + O["Dxvc"] @ dg(O["Ixv"] @ qv) @ O["Iyv"]
        vv = vv + O["Dycv"] @ dg(O["Iyc"] @ qv) @ O["Iyc"]
    if form in ("a", "s"):
        uu = uu + O["Ixv"] @ dg(O["Dxvc"] @ qu) @ O["Ixc"]
        uv = uv + O["Iyc"] @ dg(O["Dycv"] @ qu) @ O["Ixv"]
        vu = vu + O["Ixc"] @ dg(O["Dxcv"] @ qv) @ O["Iyv"]
        vv = vv + O["Iyv"] @ dg(O["Dyvc"] @ qv) @ O["Iyc"]
    out = sp.bmat([[uu, uv], [vu, vv]], format="csr")
    return 0.5 * out if form == "s" else out


def project(O, q):
    """q - G (D G)^+ D q (M = I), by a sparse saddle solve (sum p = 0)."""
    m2, mp = q.size, O["D"].shape[0]
    one = sp.csr_matrix(np.ones((1, mp)))
    K = sp.bmat([[sp.eye(m2), O["G"], None], [O["D"], None, one.T], [None, one, None]], format="csc")
    return spla.splu(K).solve(np.concatenate([q, np.zeros(mp + 1)]))[:m2]


# ---------------------------------------------------------------- the stage and the time forms
class StageSolveError(RuntimeError):
    """A stage solve that is not converged: not finite, stagnated, or out of iterations."""


class NL:
    def __init__(self, n, nu=NU, tr="s"):
        self.O, self.n, self.nu, self.tr = sops(n), n, nu, tr
        self.m2, self.mp = 2 * n * n, n * n
        self.its = self.factors = 0
        self.stats = {"solves": 0, "max_res": 0.0, "max_div": 0.0, "max_its": 0}
        one = sp.csr_matrix(np.ones((1, self.mp)))
        self._D, self._one = self.O["D"], one

    def solve(self, r, c, sv, st, U0):
        """U + c [st N(U)U - sv nu L U] + c G p = r, D U = 0 (the chord method; Newton with CHORD_REFRESH = 1).

        Convergence (user's instruction 77 1, F #482 7490938453 -- the update size alone is not a reason):
          every iterate, update and pressure finite (else StageSolveError at once);
          the update small: |dU|_2 <= NEWTON_TOL (1 + |U|_2);
          the stage equation's residual  rho_m = |U + c (st N(U)U - sv nu L U) + c G p - r|_inf / s  <= RES_TOL,
            with p the pressure of the last linear solve and s = max(|r|_inf, |U|_inf) (a velocity scale: rho_m is
            dimensionless; the equation is in velocity units, so rho_m does not scale with tau or h by itself);
          the constraint's residual  rho_d = h |D U|_inf / s  <= DIV_TOL (D ~ 1/h, so h D U is in velocity units).
        Stagnation is told from convergence: a small update with a residual over its line is not convergence; no new
        best residual in STALL_ITS iterations, or MAX_ITS iterations, raises StageSolveError. The same test runs on
        every stage of every step (the last step included). The largest rho_m / rho_d / iterations are kept
        (self.stats) for the records."""
        O, m2, mp = self.O, self.m2, self.mp
        U = np.array(U0, dtype=float, copy=True)
        Lv = (sv * self.nu) * O["L"]
        h = 1.0 / self.n
        lu = None
        best, since = np.inf, 0
        for k in range(MAX_ITS):
            Nm = st * adv_sp(O, U, self.tr) if st else sp.csr_matrix((m2, m2))
            res = U + c * (Nm @ U - Lv @ U) - r
            if lu is None or (k and k % CHORD_REFRESH == 0):   # the chord method: the Jacobian of the start (refreshed)
                J = sp.eye(m2) + c * (Nm - Lv)
                if st:
                    J = J + (c * st) * bmat_sp(O, U, self.tr)
                K = sp.bmat([[J, c * O["G"], None], [self._D, None, self._one.T], [None, self._one, None]], format="csc")
                lu = spla.splu(K)
                self.factors += 1
            x = lu.solve(np.concatenate([-res, -(self._D @ U), [0.0]]))
            U = U + x[:m2]
            self.its += 1
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(U))):
                raise StageSolveError("not finite (c = %g, iteration %d)" % (c, k + 1))
            p = x[m2:m2 + mp]
            Nn = st * adv_sp(O, U, self.tr) if st else sp.csr_matrix((m2, m2))
            scale = max(float(np.abs(r).max()), float(np.abs(U).max()), 1e-300)
            rho_m = float(np.abs(U + c * (Nn @ U - Lv @ U) + c * (O["G"] @ p) - r).max()) / scale
            rho_d = h * float(np.abs(self._D @ U).max()) / scale
            if not (np.isfinite(rho_m) and np.isfinite(rho_d)):
                raise StageSolveError("residual not finite (c = %g, iteration %d)" % (c, k + 1))
            small = float(np.linalg.norm(x[:m2])) <= NEWTON_TOL * (1.0 + float(np.linalg.norm(U)))
            if small and rho_m <= RES_TOL and rho_d <= DIV_TOL:
                st_ = self.stats
                st_["solves"] += 1
                st_["max_res"] = max(st_["max_res"], rho_m)
                st_["max_div"] = max(st_["max_div"], rho_d)
                st_["max_its"] = max(st_["max_its"], k + 1)
                return U
            r_now = max(rho_m / RES_TOL, rho_d / DIV_TOL)
            if r_now < best:
                best, since = r_now, 0
            else:
                since += 1
                if since >= STALL_ITS:
                    raise StageSolveError("stagnated (c = %g, iteration %d, residual %.2e x its line)" % (c, k + 1, r_now))
        raise StageSolveError("the stage solve did not converge in %d iterations (c = %g)" % (MAX_ITS, c))

    def sdirk(self, u, t, tau, f, a21, final, sv=1.0, st=1.0, t2=None):
        gt = GAM * tau
        g1 = gt * f(t + gt) if f is not None else 0.0
        U1 = self.solve(u + g1, gt, sv, st, u)
        K1 = (U1 - u) / gt
        g2 = gt * f(t2 if t2 is not None else t + tau) if f is not None else 0.0
        U2 = self.solve(u + a21 * tau * K1 + g2, gt, sv, st, U1)
        if final == "stiff":
            return U2
        K2 = (U2 - u - a21 * tau * K1) / gt
        return u + 0.5 * tau * (K1 + K2)

    def step(self, u, t, tau, form, f=None):
        if form == "S-a":
            return self.sdirk(u, t, tau, f, 1.0 - GAM, "stiff")
        if form == "S-b":
            return self.sdirk(u, t, tau, f, 1.0 - 2 * GAM, "b", t2=t + (1 - GAM) * tau)
        if form == "A1m":
            ub = self.solve(u + (0.5 * tau * f(t + 0.5 * tau) if f is not None else 0.0), 0.5 * tau, 1.0, 1.0, u)
            return 2 * ub - u
        if form == "A3":
            h = 0.5 * tau
            u1 = self.sdirk(u, t, h, None, 1.0 - GAM, "stiff", st=0.0)
            ub = self.solve(u1 + (0.5 * tau * f(t + 0.5 * tau) if f is not None else 0.0), 0.5 * tau, 0.0, 1.0, u1)
            return self.sdirk(2 * ub - u1, t + h, h, None, 1.0 - GAM, "stiff", st=0.0)
        raise ValueError(form)


def merge_stats(into, s):
    """The largest residuals / iterations over several solvers' stats (the records' "solve")."""
    into["solves"] = into.get("solves", 0) + s["solves"]
    for k in ("max_res", "max_div", "max_its"):
        into[k] = max(into.get(k, 0), s[k])
    return into


def run(n, steps, form, tr="s", nu=NU, stats=None):
    """With the manufactured force to T: (u(T), Newton solves per step). stats: a dict the solver's stats go into."""
    S = NL(n, nu, tr)
    u = project(S.O, exact(n, 0.0))
    tau = T_END / steps
    f = lambda s: force(n, s, nu)                           # noqa: E731
    for k in range(steps):
        u = S.step(u, k * tau, tau, form, f)
    if stats is not None:
        merge_stats(stats, S.stats)
    return u, S.its / steps


def free(n, form, tr, nu, cfl, nsteps=16, stats=None):
    """No force: (max ratio - 1, min ratio - 1, max momentum change x h^2, max divergence) over nsteps."""
    S = NL(n, nu, tr)
    O = S.O
    u = project(O, exact(n, 0.0))
    tau = cfl / (n * float(np.abs(u).max()))
    m, h2 = n * n, 1.0 / (n * n)
    s0 = np.array([u[:m].sum(), u[m:].sum()])
    hi, lo, mom, div = -1e300, 1e300, 0.0, 0.0
    for k in range(nsteps):
        e0 = float(np.linalg.norm(u))
        u = S.step(u, k * tau, tau, form)
        r = float(np.linalg.norm(u)) / e0 - 1.0
        hi, lo = max(hi, r), min(lo, r)
        mom = max(mom, float(np.abs(np.array([u[:m].sum(), u[m:].sum()]) - s0).max()) * h2)
        div = max(div, float(np.abs(O["D"] @ u).max()))
    if stats is not None:
        merge_stats(stats, S.stats)
    return hi, lo, mom, div


# ---------------------------------------------------------------- readings (D's #518 100.3, head e0f79be)
D_HEAD = "e0f79be"
HARD_N, HARD_STEPS, HARD_CFLS, HARD_NUS = 12, 16, (0.5, 2.0, 5.0), (0.0, NU)
T_N, T_STEPS = 12, (8, 16, 32, 64)
D_T = {("s", "S-a"): (5.8804e-05, 1.4973e-05, 3.7770e-06), ("s", "S-b"): (1.2125e-04, 3.0329e-05, 7.5840e-06),
       ("s", "A1m"): (2.4987e-04, 6.2512e-05, 1.5631e-05), ("s", "A3"): (4.9164e-04, 1.2315e-04, 3.0802e-05),
       ("c", "S-a"): (5.8800e-05, 1.4973e-05, 3.7768e-06), ("c", "S-b"): (1.2124e-04, 3.0327e-05, 7.5836e-06),
       ("c", "A1m"): (2.4986e-04, 6.2509e-05, 1.5630e-05), ("c", "A3"): (4.9163e-04, 1.2315e-04, 3.0801e-05)}
SPACE = {12: 256, 16: 512, 24: 2048, 32: 4096}                   # A's steps (D: "A の本の前提の行で確かめる")
D_S = {"s": {12: 4.090573e-06, 16: 7.783551e-07, 24: 6.790582e-08, 32: 1.225291e-08},
       "c": {12: 9.460129e-06, 16: 1.670978e-06, 24: 1.411407e-07, 32: 2.504585e-08}}
LINES = {"T": {"ratio": (3.7, 4.3), "value": (0.9, 1.1)}, "S": {"slope": (5.7, 6.3), "value": (0.9, 1.1)},
         "premise": 0.10}
K_D8 = {("S-a", "s"): 8.996285763e-05, ("S-a", "c"): 1.556884749e-04, ("S-b", "s"): 1.758882925e-04,
        ("S-b", "c"): 2.186778788e-04, ("A1m", "s"): 3.412110945e-04,
        ("A1m", "c"): 3.840684657e-04, ("A3", "s"): 6.263712948e-04, ("A3", "c"): 6.806612599e-04}   # D's run, N = 8, 8 steps
K_TOL = 1e-6


def hard_line():
    """Every hard row's line: roundline's matrix form at density ratio 1 and N = 12 (F #482 7482393930; D's 1e-11 /
    1e-10 are recorded next to it)."""
    return RL.Line("matrix", ratio=1.0, n=HARD_N)


def hard_rows():
    """N-1 (skew x S-b, A1m, A3: max ratio - 1), N-2 (skew x A1m, A3, nu = 0: |ratio - 1|), N-3 (8 arms, nu = 0.05,
    CFL 0.5, 2: momentum x h^2, divergence)."""
    out = {"N-1": {}, "N-2": {}, "N-3": {}, "solve": {}}
    for form in ("S-b", "A1m", "A3"):
        for nu in HARD_NUS:
            for cfl in HARD_CFLS:
                st = out["solve"].setdefault("s_%s_nu%g_cfl%g" % (form, nu, cfl), {})
                hi, lo, mom, div = free(HARD_N, form, "s", nu, cfl, HARD_STEPS, stats=st)
                out["N-1"]["%s_nu%g_cfl%g" % (form, nu, cfl)] = hi
                if nu == 0.0 and form in ("A1m", "A3"):
                    out["N-2"]["%s_cfl%g" % (form, cfl)] = max(abs(hi), abs(lo))
    for tr in ("s", "c"):
        for form in FORMS:
            for cfl in (0.5, 2.0):
                st = out["solve"].setdefault("%s_%s_nu%g_cfl%g" % (tr, form, NU, cfl), {})
                hi, lo, mom, div = free(HARD_N, form, tr, NU, cfl, HARD_STEPS, stats=st)
                out["N-3"]["%s_%s_cfl%g" % (tr, form, cfl)] = {"momentum": mom, "divergence": div}
    return out


def hard_words(h):
    L = hard_line()
    n1 = all(RL.ok(L, max(0.0, v)) for v in h["N-1"].values())
    n2 = all(RL.ok(L, v) for v in h["N-2"].values())
    n3 = all(RL.ok(L, v["momentum"]) and RL.ok(L, v["divergence"]) for v in h["N-3"].values())
    return {"N-1": "当たり" if n1 else "外れ", "N-2": "当たり" if n2 else "外れ", "N-3": "当たり" if n3 else "外れ",
            "line": L.to_json()}


def time_rows():
    out = {}
    for tr in ("s", "c"):
        for form in FORMS:
            st = {}
            us = [run(T_N, s, form, tr, stats=st)[0] for s in T_STEPS]
            d = [float(np.abs(us[j] - us[j + 1]).max()) for j in range(3)]
            out[(tr, form)] = {"d": d, "ratios": [d[0] / d[1], d[1] / d[2]], "solve": st}
    return out


def time_words(t):
    L = LINES["T"]
    per = {}
    for k, v in t.items():
        rv = [x / y for x, y in zip(v["d"], D_T[k])]
        per["%s_%s" % k] = {"ok": all(L["ratio"][0] <= x <= L["ratio"][1] for x in v["ratios"])
                            and all(L["value"][0] <= x <= L["value"][1] for x in rv), "ratios": v["ratios"], "over_D": rv}
    return {"word": "当たり" if all(p["ok"] for p in per.values()) else "外れ", "per": per}


def space_keys():
    return [(tr, n, s) for tr in ("s", "c") for n, s0 in SPACE.items() for s in (s0, s0 // 2)]


def space_one(key):
    tr, n, s = key
    t0 = time.time()
    st = {}
    u, its = run(n, s, "S-a", tr, stats=st)
    return {"error": float(np.abs(u - exact(n, T_END)).max()), "its_per_step": its, "seconds": time.time() - t0,
            "solve": st}


def space_words(r, tr):
    """r: {(tr, n, steps): record}. Premise per N: |e(s/2) - e(s)| / e(s) <= 0.10 and the roundoff line of s steps
    (roundline) <= 0.1 e(s); slopes 16 -> 24 -> 32 in 6 +- 0.3; values 0.9 .. 1.1 of D's (time-exact)."""
    ns = sorted(SPACE)
    rows, bad = {}, []
    for n in ns:
        a, b = r.get((tr, n, SPACE[n])), r.get((tr, n, SPACE[n] // 2))
        if a is None or b is None:
            return {"word": "確かめられない（本が欠けている）"}
        pre = abs(b["error"] - a["error"]) / a["error"]
        ro = RL.Line("steps", nsteps=SPACE[n]).value / a["error"]       # the roundoff line of s steps / the error
        rows[n] = {"error": a["error"], "premise": pre, "roundoff_over_error": ro, "over_D": a["error"] / D_S[tr][n]}
        if pre > LINES["premise"] or ro > RL.PRE_FRACTION:
            bad.append(n)
    es = [rows[n]["error"] for n in ns]
    sl = [math.log(es[i] / es[i + 1]) / math.log(ns[i + 1] / ns[i]) for i in range(len(ns) - 1)]
    out = {"rows": {str(n): v for n, v in rows.items()}, "slopes": sl}
    if bad:
        out["word"] = "確かめられない（前提：時間の誤差か丸め）"
        out["bad"] = bad
        return out
    L = LINES["S"]
    ok = all(L["slope"][0] <= x <= L["slope"][1] for x in sl[1:]) and \
        all(L["value"][0] <= rows[n]["over_D"] <= L["value"][1] for n in ns)
    out["word"] = "当たり" if ok else "外れ"
    return out


def obs_rows():
    """D 100.3 (4): the arms without a proof (record only): skew x S-a, cons x S-a / S-b / A1m / A3."""
    out = {}
    for tr, form in (("s", "S-a"), ("c", "S-a"), ("c", "S-b"), ("c", "A1m"), ("c", "A3")):
        for nu in HARD_NUS:
            for cfl in HARD_CFLS:
                st = {}
                hi, lo, _, _ = free(HARD_N, form, tr, nu, cfl, HARD_STEPS, stats=st)
                out["%s_%s_nu%g_cfl%g" % (tr, form, nu, cfl)] = {"max": hi, "min": lo, "solve": st}
    return out


# ---------------------------------------------------------------- tool rows
TOOL_LINES = {"B": 1e-12, "force": 1e-6, "chord": 1e-12, "K8": K_TOL}


def tools():
    ok, info = {}, {}
    O = sops(8)
    rng = np.random.default_rng(0)
    F, q = rng.standard_normal(128), rng.standard_normal(128)
    b = max(float(np.abs(adv_sp(O, F, tr) @ q - bmat_sp(O, q, tr) @ F).max() / np.abs(adv_sp(O, F, tr) @ q).max())
            for tr in ("s", "c"))
    ok["B"], info["B"] = b <= TOOL_LINES["B"], b
    # the force against central differences of the analytic u, v (t, x, y), at 64 points and 3 times
    x, y = rng.uniform(0, 1, 64), rng.uniform(0, 1, 64)
    worst = 0.0
    for t in (0.0, 0.1, 0.25):
        e = 1e-4
        U = lambda xx, yy, tt: sol(xx, yy, tt)[0]           # noqa: E731
        V = lambda xx, yy, tt: sol(xx, yy, tt)[1]           # noqa: E731
        for W, k in ((U, 2), (V, 3)):
            wt = (W(x, y, t + e) - W(x, y, t - e)) / (2 * e)
            wx = (W(x + e, y, t) - W(x - e, y, t)) / (2 * e)
            wy = (W(x, y + e, t) - W(x, y - e, t)) / (2 * e)
            lap = (W(x + e, y, t) + W(x - e, y, t) + W(x, y + e, t) + W(x, y - e, t) - 4 * W(x, y, t)) / (e * e)
            fd = wt + U(x, y, t) * wx + V(x, y, t) * wy - NU * lap
            worst = max(worst, float(np.abs(fd - sol(x, y, t)[k]).max() / np.abs(sol(x, y, t)[k]).max()))
    ok["force"], info["force"] = worst <= TOOL_LINES["force"], worst
    # the chord method gives the stage of Newton's method (one stage, N = 8, CFL 2)
    S = NL(8, NU, "s")
    u = project(S.O, exact(8, 0.0))
    tau = 2.0 / (8 * float(np.abs(u).max()))
    a = S.solve(u, 0.5 * tau, 1.0, 1.0, u)
    global CHORD_REFRESH
    saved = CHORD_REFRESH
    try:
        CHORD_REFRESH = 1                                   # a new Jacobian every iteration = Newton
        bnew = NL(8, NU, "s").solve(u, 0.5 * tau, 1.0, 1.0, u)
    finally:
        CHORD_REFRESH = saved
    ch = float(np.abs(a - bnew).max())
    ok["chord"], info["chord"] = ch <= TOOL_LINES["chord"], ch
    # D's script at N = 8, 8 steps (not a read grid): the errors at T
    k8 = {}
    for (form, tr), want in K_D8.items():
        e = float(np.abs(run(8, 8, form, tr)[0] - exact(8, T_END)).max())
        k8["%s_%s" % (form, tr)] = e / want - 1.0
    ok["K8"], info["K8"] = bool(max(abs(v) for v in k8.values()) <= TOOL_LINES["K8"]), k8
    # the gate (the same operators as advect_steady): its tool rows K3 and G1 .. G3
    oks, inf = AS.tools(verbose=False)
    for kk in ("K3", "G1", "G2", "G3"):
        ok["AS_" + kk], info["AS_" + kk] = oks[kk], inf[kk]
    return ok, info


def precheck_rows():
    """The hard rows at the most severe setting (CFL 5, nu = 0: N-2 of A1m; CFL 2: N-3 momentum / divergence of the
    skew x S-a arm) against 0.1 x the line (#593)."""
    L = hard_line()
    hi, lo, _, _ = free(HARD_N, "A1m", "s", 0.0, max(HARD_CFLS), HARD_STEPS)
    _, _, mom, div = free(HARD_N, "S-a", "s", NU, 2.0, HARD_STEPS)
    return RL.precheck({"N-2": (L, max(abs(hi), abs(lo))), "N-3 momentum": (L, mom), "N-3 divergence": (L, div)})


# ---------------------------------------------------------------- main
def solve_check(h, t, o, r):
    """The records' stage solves (user 77, B 7492085963 1: every word row from solves with a residual record):
    over every row, the number of solves and the largest residuals / iterations; rows without a record are listed."""
    rows = {}
    rows.update({"hard_" + k: v for k, v in h.get("solve", {}).items()})
    rows.update({"time_%s_%s" % k if isinstance(k, tuple) else "time_" + k: v.get("solve") for k, v in t.items()})
    rows.update({"obs_" + k: v.get("solve") for k, v in o.items()})
    rows.update({"space_" + str(k): v.get("solve") for k, v in r.items()})
    missing = sorted(k for k, v in rows.items() if not v or not v.get("solves"))
    have = [v for v in rows.values() if v and v.get("solves")]
    return {"rows": len(rows), "missing": missing, "solves": sum(v["solves"] for v in have),
            "max_res": max((v["max_res"] for v in have), default=None), "max_div": max((v["max_div"] for v in have), default=None),
            "max_its": max((v["max_its"] for v in have), default=None), "lines": {"res": RES_TOL, "div": DIV_TOL},
            "ok": bool(have) and not missing and all(v["max_res"] <= RES_TOL and v["max_div"] <= DIV_TOL for v in have)}


def _space_job(args):
    outdir, code, key = args
    from prototypes.runkit import CaseStore
    store = CaseStore(outdir, code, resume=True, settings={"SPACE": {str(k): v for k, v in SPACE.items()}})
    name = "%s_n%d_s%d" % key
    if not store.has(name):
        store.put(name, space_one(key))
    return name


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from prototypes.runkit import CaseStore, code_sha
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, info = tools()
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, default=str), flush=True)
        return 0 if all(ok.values()) else 1
    outdir, out = argv[0], argv[1]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    code = code_sha([os.path.abspath(__file__), os.path.abspath(AS.__file__)])
    CaseStore(outdir, code, settings={"SPACE": {str(k): v for k, v in SPACE.items()}})   # refuses a non-empty place
    t0 = time.time()
    ok, info = tools()
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    pre_ok, pre = precheck_rows()
    print("PRECHECK ok=%s %s" % (pre_ok, json.dumps({k: v["ratio"] for k, v in pre.items()})), flush=True)
    rec = {"pred": PRED, "pred_source": PRED_SOURCE, "tools": ok, "tools_info": info, "precheck": pre, "d_head": D_HEAD,
           "note": "方式：CCD から導いた作用素（δ・ι）＋ CCD の D₂。運ぶ場＝段の値（非線形）。段の式は chord 法（A の作り：止める線は D の Newton 法と同じ）"}
    if not (all(ok.values()) and pre_ok):
        rec["words"] = {"all": "読まない（道具の行か、流す前の確かめ）"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1)
        print("stage=stopped (tools or precheck)", flush=True)
        return 1
    h = hard_rows()
    print("stage=hard %.0fs" % (time.time() - t0), flush=True)
    t = time_rows()
    print("stage=time %.0fs" % (time.time() - t0), flush=True)
    o = obs_rows()
    print("stage=obs %.0fs" % (time.time() - t0), flush=True)
    keys = sorted(space_keys(), key=lambda k: -k[1] ** 2 * k[2])
    jobs = [(outdir, code, k) for k in keys]
    workers = int(os.environ.get("WORKERS", "2"))
    if workers <= 1:                                         # in this process (the small end-to-end test)
        for j in jobs:
            print("run=%s %.0fs" % (_space_job(j), time.time() - t0), flush=True)
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for name in ex.map(_space_job, jobs):
                print("run=%s %.0fs" % (name, time.time() - t0), flush=True)
    store = CaseStore(outdir, code, resume=True, settings={"SPACE": {str(k): v for k, v in SPACE.items()}})
    names = {"%s_n%d_s%d" % k: k for k in space_keys()}
    got = store.load_all(list(names))
    r = {names[k]: v for k, v in got.items()}
    words = {"堅い": hard_words(h), "時間": time_words(t), "空間 主（歪対称）": space_words(r, "s"),
             "空間 対照（保存）": space_words(r, "c")}
    rec["solve_check"] = solve_check(h, t, o, r)
    rec.update(words=words, hard=h, time={"%s_%s" % k: v for k, v in t.items()}, obs=o,
               space={"%s_n%d_s%d" % k: v for k, v in r.items()}, read_back=store.read_back, seconds=time.time() - t0)
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + json.dumps({k: (v.get("word") if isinstance(v, dict) and "word" in v else v)
                                 for k, v in words.items()}, ensure_ascii=False, default=str)[:600], flush=True)
    print("stage=done", flush=True)
    return 0


PRED_SOURCE = "D：#518 100 節（head e0f79be、未監修。#482 7482393930）。A：その読み（この台本の行）。丸めの線は prototypes/roundline（F）"
PRED = {
    "堅い N-1": {"D": "100.3 (1) N-1：ステップごとのノルムの比 − 1 の最大（ν = 0・0.05 × CFL 0.5・2・5、歪対称 × S-b・(A1m)・(A3) の 18 組）"
                       "+2.2e-16。線 ≤ 1e-11（Newton 法の止める線が 1e-13 の時）",
                 "A": "同じ 18 組の max(0, 比 − 1) ≤ roundline.Line(matrix, ratio = 1, n = 12)（1e-9）。D の線 1e-11 は記録に並べる"},
    "堅い N-2": {"D": "100.3 (1) N-2：同じ量の絶対値（ν = 0）、歪対称 × (A1m)・(A3) の 6 組：2.2e-16（厳密に保つ）。線 ≤ 1e-11",
                 "A": "同じ 6 組の |比 − 1| ≤ 同じ線"},
    "堅い N-3": {"D": "100.3 (1) N-3：運動量の総量の変化（× h²）の最大、離散の発散の最大（ν = 0.05 × CFL 0.5・2、8 つの腕の 16 組）："
                       "4.5e-15、8.0e-14。線 ≤ 1e-11、≤ 1e-10",
                 "A": "同じ 16 組で、運動量・発散が同じ線以下"},
    "時間": {"D": "100.3 (2)：N = 12、8・16・32・64 段の逐次の差（両成分の最大）。歪対称 × S-a 5.8804e-05・1.4973e-05・3.7770e-06、"
                  "S-b 1.2125e-04・3.0329e-05・7.5840e-06、(A1m) 2.4987e-04・6.2512e-05・1.5631e-05、(A3) 4.9164e-04・1.2315e-04・"
                  "3.0802e-05。保存 × S-a 5.8800e-05・1.4973e-05・3.7768e-06、S-b 1.2124e-04・3.0327e-05・7.5836e-06、(A1m) 2.4986e-04・"
                  "6.2509e-05・1.5630e-05、(A3) 4.9163e-04・1.2315e-04・3.0801e-05。比は全て [3.7, 4.3]。差の値は台本の 0.9〜1.1 倍",
             "A": "8 つの腕のそれぞれで、比 2 つが [3.7, 4.3]、差 3 つが台本の [0.9, 1.1] 倍"},
    "空間": {"D": "100.3 (3)：半離散の式の時間について厳密な解と製造解の差の最大。歪対称 4.090573e-06・7.783551e-07・6.790582e-08・"
                  "1.225291e-08（N = 12・16・24・32、傾き 5.768・6.015・5.952）、保存 9.460129e-06・1.670978e-06・1.411407e-07・"
                  "2.504585e-08（6.026・6.095・6.010）。線：傾き 6 ± 0.3（N = 16・24・32 の 2 つ）、値は台本の 0.9〜1.1 倍。"
                  "A の本で読む時は、時間の誤差が空間の誤差の 1/10 以下になる刻みで（2 つのステップ数の誤差の差で確かめる）",
             "A": "S-a、N = 12・16・24・32 を 256・512・2048・4096 段（A の選び）。前提：各 N で |e(s/2) − e(s)| ÷ e(s) ≤ 0.10 と、"
                  "s 段の丸めの線（roundline の steps）÷ e(s) ≤ 0.1。外れたらその形の語を読まない。傾き 16 → 24、24 → 32 が "
                  "[5.7, 6.3]、4 つの値が D の [0.9, 1.1] 倍"},
    "観測": {"D": "100.3 (4)：証明の無い腕（歪対称 × S-a、保存 × S-a・S-b・(A1m)・(A3)）のノルムの比 − 1 の最大／最小。線は置かない",
             "A": "記録（語は無い）"},
}


if __name__ == "__main__":
    raise SystemExit(main())
