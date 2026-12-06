"""#145 F (B 7459396278 の順：PR-2 の次 = 定常の運ぶ場の本、時間の形を引数に。補間 ι の門の行は #579): D's #518 79.5
(V-1 .. V-7) and 86.1 / 86.2 (the time forms (a), single phase), head of design/482-26-skeleton named in PRED.

Space (D's 79.1, point values: u at (x_v, y_c), v at (x_c, y_v), p at (x_c, y_c); periodic, side 1, h = 1/N):
  delta_vc = D0 T6, iota_c = the FCCD 6th-order interpolation (prototypes/g1/ccd_stagger, through the gate's call:
  "CCD から導いた作用素"), delta_cv = -delta_vc^T, iota_v = iota_c^T; the viscosity L = the library's CCD D2 (ccd_matrices
  through call: "CCD"). Divergence D = [delta^x_vc, delta^y_vc], gradient G = -D^T.
  Transport of the steady field F (the analytic field of 79.5 at the points, projected once by the discrete projection):
  the conservative form N_c, the advective form N_a, the skew-symmetric N_s = (N_c + N_a)/2 (D's 482_115 ``adv``; the 2-D
  products are NOT read by the gate: tool rows K2 / V-1). Main: N_s. Control: N_c.
Time (the form is an argument; D's 86.1 (a)): every implicit stage solves the saddle system
  (I - c A) U + c G p = r, D U = 0 (with sum p = 0), A = nu L - N:
  S-a   SDIRK2 as G1 (gamma = 1 - 1/sqrt 2, stage times t + gamma tau, t + tau; u_{n+1} = U_2)
  S-b   the same stage matrix, a21 = 1 - 2 gamma, stage times t + gamma tau, t + (1 - gamma) tau, u_{n+1} = u_n +
        (tau/2)(K_1 + K_2)
  A1m   the midpoint rule: (I - tau A/2) u_{n+1} + tau G p = (I + tau A/2) u_n + tau f(t + tau/2), D u_{n+1} = 0
  A3    S-a on nu L (no transport, no force) with tau/2; the midpoint rule on -N with f(t + tau/2); S-a on nu L again
A's form is the saddle system per stage, not D's projected ODE (Z^T A Z): tool row K1 compares the one-step maps.
Solution: u = e^{-t}(sin Kx cos Ky, -cos Kx sin Ky), p = 0, f = u_t + (w . grad) u - nu Lap u (analytic, points), K = 2 pi,
nu = 0.05, T = 0.25.
Usage: python -m prototypes.g1.advect_steady --tools
       python -m prototypes.g1.advect_steady <out.json>
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

from prototypes import opclass as OC
from prototypes.g1 import ccd_stagger as CS

KW, NU, T_END = 2 * math.pi, 0.05, 0.25
GAM = 1.0 - 1.0 / math.sqrt(2.0)
W_AMP, W_MEAN, W_PH = 0.6, (1.0, 0.5), (0.7, 0.3)
FORMS = ("S-a", "S-b", "A1m", "A3")
CLASS_STAGGER = "CCD から導いた作用素"


# ---------------------------------------------------------------- operators
_OPS = {}


def ccd_d2(n, via_call=True):
    from basilisk_cupy.discretization import ccd
    f = OC.call if via_call else (lambda g, *a: g(*a))
    D2 = f(ccd.ccd_matrices, n, 1.0 / n, "periodic", "periodic")[1]
    return np.asarray(D2.todense() if hasattr(D2, "todense") else D2)


def ops(n):
    if n in _OPS:
        return _OPS[n]
    dvc, ic = OC.call(CS.delta_vc, n), OC.call(CS.iota_c, n)
    dcv, iv = -dvc.T, ic.T
    L1 = ccd_d2(n)
    I = np.eye(n)
    X = lambda A: np.kron(A, I)                     # noqa: E731  along x (the first index)
    Y = lambda A: np.kron(I, A)                     # noqa: E731  along y
    O = {"n": n, "Dxvc": X(dvc), "Dxcv": X(dcv), "Ixc": X(ic), "Ixv": X(iv), "Dyvc": Y(dvc), "Dycv": Y(dcv),
         "Iyc": Y(ic), "Iyv": Y(iv), "Lap": X(L1) + Y(L1), "d1": (dvc, dcv, ic, iv)}
    O["D"] = np.hstack([O["Dxvc"], O["Dyvc"]])
    O["G"] = -O["D"].T
    m = n * n
    L2 = np.zeros((2 * m, 2 * m))
    L2[:m, :m] = O["Lap"]
    L2[m:, m:] = O["Lap"]
    O["L"] = L2
    _OPS[n] = O
    return O


def adv(O, F, form):
    """The transport matrix (2N^2 x 2N^2) of the field F (u points, v points). form: "c", "a", "s" (D's 482_115)."""
    m = O["n"] ** 2
    Fu, Fv = F[:m], F[m:]
    fxc, fyn, fxn, fyc = O["Ixc"] @ Fu, O["Ixv"] @ Fv, O["Iyv"] @ Fu, O["Iyc"] @ Fv
    out = np.zeros((2 * m, 2 * m))
    if form in ("c", "s"):
        out[:m, :m] += O["Dxcv"] @ (fxc[:, None] * O["Ixc"]) + O["Dyvc"] @ (fyn[:, None] * O["Iyv"])
        out[m:, m:] += O["Dxvc"] @ (fxn[:, None] * O["Ixv"]) + O["Dycv"] @ (fyc[:, None] * O["Iyc"])
    if form in ("a", "s"):
        out[:m, :m] += O["Ixv"] @ (fxc[:, None] * O["Dxvc"]) + O["Iyc"] @ (fyn[:, None] * O["Dycv"])
        out[m:, m:] += O["Ixc"] @ (fxn[:, None] * O["Dxcv"]) + O["Iyv"] @ (fyc[:, None] * O["Dyvc"])
    return 0.5 * out if form == "s" else out


def pts(n):
    h = 1.0 / n
    i = np.arange(n) * h
    xu, yu = np.meshgrid(i, i + h / 2, indexing="ij")
    xv, yv = np.meshgrid(i + h / 2, i, indexing="ij")
    return xu, yu, xv, yv


def w_fun(x, y, amp=W_AMP):
    return (W_MEAN[0] + amp * np.sin(KW * x + W_PH[0]) * np.cos(KW * y + W_PH[1]),
            W_MEAN[1] - amp * np.cos(KW * x + W_PH[0]) * np.sin(KW * y + W_PH[1]))


def w_points(n, amp=W_AMP):
    xu, yu, xv, yv = pts(n)
    return np.concatenate([w_fun(xu, yu, amp)[0].ravel(), w_fun(xv, yv, amp)[1].ravel()])


def project(O, q):
    """The discrete projection (M = I): q - G (D G)^+ D q (least squares: D G has the constants as its null space)."""
    p = np.linalg.lstsq(O["D"] @ O["G"], O["D"] @ q, rcond=None)[0]
    return q - O["G"] @ p


def field(n, amp=W_AMP):
    O = ops(n)
    return project(O, w_points(n, amp))


def u_exact(n, t):
    xu, yu, xv, yv = pts(n)
    e = math.exp(-t)
    return np.concatenate([(np.sin(KW * xu) * np.cos(KW * yu) * e).ravel(), (-np.cos(KW * xv) * np.sin(KW * yv) * e).ravel()])


def forcing0(n, nu=NU):
    """f at t = 0 (time factor e^{-t}): u_t + (w . grad) u - nu Lap u with the analytic w, at the points."""
    xu, yu, xv, yv = pts(n)
    wxu, wyu = w_fun(xu, yu)
    wxv, wyv = w_fun(xv, yv)
    su, cu, sv, cv = np.sin(KW * xu), np.cos(KW * xu), np.sin(KW * xv), np.cos(KW * xv)
    syu, cyu, syv, cyv = np.sin(KW * yu), np.cos(KW * yu), np.sin(KW * yv), np.cos(KW * yv)
    c = -1.0 + nu * 2 * KW * KW
    fu = c * su * cyu + wxu * (KW * cu * cyu) + wyu * (-KW * su * syu)
    fv = c * (-cv * syv) + wxv * (KW * sv * syv) + wyv * (-KW * cv * cyv)
    return np.concatenate([fu.ravel(), fv.ravel()])


# ---------------------------------------------------------------- the saddle stage and the time forms
class Saddle:
    """Solves (I - c A) U + c G p = r, D U = 0, sum p = 0 (one LU per (A, c))."""

    def __init__(self, O, A, c):
        m2, mp = A.shape[0], O["D"].shape[0]
        M = np.zeros((m2 + mp + 1, m2 + mp + 1))
        M[:m2, :m2] = np.eye(m2) - c * A
        M[:m2, m2:m2 + mp] = c * O["G"]
        M[m2:m2 + mp, :m2] = O["D"]
        M[m2:m2 + mp, -1] = 1.0
        M[-1, m2:m2 + mp] = 1.0
        self.lu = sla.lu_factor(M)
        self.m2, self.mp = m2, mp

    def __call__(self, r):
        x = sla.lu_solve(self.lu, np.concatenate([r, np.zeros(self.mp + 1)]))
        return x[:self.m2]


class Stepper:
    """One time form on (A_V = nu L, A_T = -N); forcing g(t) (a vector function) or None."""

    def __init__(self, O, AV, AT, tau, form):
        self.form, self.tau, self.O = form, tau, O
        A = AV + AT
        if form in ("S-a", "S-b"):
            self.S = Saddle(O, A, GAM * tau)
            self.A = A
        elif form == "A1m":
            self.S = Saddle(O, A, 0.5 * tau)
            self.Ap = np.eye(A.shape[0]) + 0.5 * tau * A
        elif form == "A3":
            self.V = Saddle(O, AV, GAM * 0.5 * tau)
            self.T = Saddle(O, AT, 0.5 * tau)
            self.Tp = np.eye(A.shape[0]) + 0.5 * tau * AT
        else:
            raise ValueError(form)

    @staticmethod
    def _sdirk(S, u, tau, g1=None, g2=None, a21=1.0 - GAM, final="stiff"):
        gt = GAM * tau
        U1 = S(u + (gt * g1 if g1 is not None else 0.0))
        K1 = (U1 - u) / gt                                          # includes the pressure and the stage's force
        U2 = S(u + a21 * tau * K1 + (gt * g2 if g2 is not None else 0.0))
        if final == "stiff":
            return U2
        K2 = (U2 - u - a21 * tau * K1) / gt
        return u + 0.5 * tau * (K1 + K2)

    def step(self, u, t, g=None):
        tau = self.tau
        G = (lambda s: g(s)) if g is not None else (lambda s: None)    # noqa: E731
        if self.form == "S-a":
            return self._sdirk(self.S, u, tau, G(t + GAM * tau), G(t + tau))
        if self.form == "S-b":
            return self._sdirk(self.S, u, tau, G(t + GAM * tau), G(t + (1 - GAM) * tau), a21=1.0 - 2 * GAM, final="b")
        if self.form == "A1m":
            f = G(t + 0.5 * tau)
            return self.S(self.Ap @ u + (tau * f if f is not None else 0.0))
        h = 0.5 * tau
        u = self._sdirk(self.V, u, h)
        f = G(t + 0.5 * tau)
        u = self.T(self.Tp @ u + (tau * f if f is not None else 0.0))
        return self._sdirk(self.V, u, h)


def parts(n, nu=NU, tr="s", amp=W_AMP):
    O = ops(n)
    F = field(n, amp)
    return O, nu * O["L"], -adv(O, F, tr), F


def march(n, steps, form, tr="s", nu=NU, keep=False):
    """The run: u at T, the per-step divergence and momentum, from the manufactured solution."""
    O, AV, AT, F = parts(n, nu, tr)
    tau = T_END / steps
    st = Stepper(O, AV, AT, tau, form)
    f0 = forcing0(n, nu)
    g = lambda s: f0 * math.exp(-s)              # noqa: E731
    u = u_exact(n, 0.0)
    m = n * n
    h2 = 1.0 / m
    div = mom = 0.0
    fsum = max(abs(float(f0[:m].sum())), abs(float(f0[m:].sum()))) * h2
    for k in range(steps):
        u = st.step(u, k * tau, g)
        div = max(div, float(np.abs(O["D"] @ u).max()))
        mom = max(mom, abs(float(u[:m].sum()) * h2), abs(float(u[m:].sum()) * h2))
    ex = u_exact(n, T_END)
    r = {"n": n, "steps": steps, "form": form, "tr": tr, "error": float(np.abs(u - ex).max()), "div_max": div,
         "mom_max": mom, "force_sum": fsum}
    if keep:
        r["u"] = u
    return r


def one_step_map(n, form, nu, tau, tr="s"):
    """The one-step map without force, on the divergence-free space (orthonormal basis Z of ker D): Z^T Phi Z."""
    O, AV, AT, F = parts(n, nu, tr)
    Z = sla.null_space(O["D"])
    st = Stepper(O, AV, AT, tau, form)
    return Z, np.column_stack([Z.T @ st.step(Z[:, k], 0.0) for k in range(Z.shape[1])])


def cfl_tau(n, cfl, F):
    return cfl / (n * float(np.abs(F).max()))


# ---------------------------------------------------------------- readings (lines in LINES; D's numbers in D_*)
A_N, A_STEPS = 12, (8, 16, 32, 64)                        # 86.2 A-3 (and V-5: its S-a row)
A1_NUS, A1_CFLS = (0.0, NU), (0.5, 5.0, 50.0)             # 86.2 A-1 / 79.5 V-6
A2_FAC = 1e3                                              # 86.2 A-2: tau = 1e3 h^2 / nu
D_A3 = {"A3": (6.7849e-04, 1.7012e-04, 4.2561e-05), "A1m": (8.4088e-05, 2.0924e-05, 5.2249e-06),
        "S-b": (4.1237e-05, 1.0215e-05, 2.5436e-06), "S-a": (2.1048e-05, 5.2434e-06, 1.3089e-06)}
D_A2 = {"A3": 1.27e-06, "A1m": 0.9996, "S-b": 5.01e-04, "S-a": 5.01e-04}
LINES = {"A-1": 1e-12, "A-2": {"A3": ("<=", 1e-4), "S-b": ("<=", 1e-2), "S-a": ("<=", 1e-2), "A1m": (">=", 0.99)},
         "A-3": {"ratio": (3.7, 4.3), "value": (0.9, 1.1)}, "A-5": 1e-12, "V-6c": 1e-3}


def a1_rows():
    """A-1 / V-6: ||Phi||_2 - 1 of the one-step map without force (the divergence-free space), N_s, each form; and the
    control N_c with S-a."""
    out = {}
    O, AV, AT, F = parts(A_N)
    for form in FORMS:
        for nu in A1_NUS:
            for cfl in A1_CFLS:
                _, P = one_step_map(A_N, form, nu, cfl_tau(A_N, cfl, F))
                out["%s_s_nu%g_cfl%g" % (form, nu, cfl)] = float(np.linalg.norm(P, 2)) - 1.0
    for nu in A1_NUS:
        for cfl in A1_CFLS:
            _, P = one_step_map(A_N, "S-a", nu, cfl_tau(A_N, cfl, F), tr="c")
            out["S-a_c_nu%g_cfl%g" % (nu, cfl)] = float(np.linalg.norm(P, 2)) - 1.0
    return out


def a2_rows():
    """A-2: the stiff viscous mode v = (-1)^i (x index), u = 0; one step with tau = 1e3 h^2 / nu, no force."""
    n = A_N
    O, AV, AT, F = parts(n)
    v = np.zeros((2, n, n))
    v[1] = ((-1.0) ** np.arange(n))[:, None]
    w = v.reshape(-1)
    out = {"in_divfree": float(np.abs(O["D"] @ w).max())}
    for form in FORMS:
        st = Stepper(O, AV, AT, A2_FAC / (NU * n * n), form)
        out[form] = float(np.linalg.norm(st.step(w, 0.0)) / np.linalg.norm(w))
    return out


def a3_rows():
    """A-3 / V-5: the successive differences of u(T) at N = 12, steps 8 .. 64, each form (main N_s)."""
    out = {}
    for form in FORMS:
        us = [march(A_N, s, form, keep=True) for s in A_STEPS]
        d = [float(np.abs(us[i]["u"] - us[i + 1]["u"]).max()) for i in range(3)]
        out[form] = {"diffs": d, "ratios": [d[0] / d[1], d[1] / d[2]],
                     "div_max": max(r["div_max"] for r in us), "mom_max": max(r["mom_max"] for r in us),
                     "errors": [r["error"] for r in us]}
    return out


def a_words(a1, a2, a3):
    w = {}
    s_keys = [k for k in a1 if "_s_" in k]
    worst = max(a1[k] for k in s_keys)
    w["A-1"] = {"word": "当たり" if worst <= LINES["A-1"] else "外れ", "worst": worst,
                "per_form": {f: max(a1[k] for k in s_keys if k.startswith(f + "_")) for f in FORMS}}
    c0 = [a1["S-a_c_nu0_cfl%g" % c] for c in A1_CFLS]
    c1 = [a1["S-a_c_nu%g_cfl%g" % (NU, c)] for c in A1_CFLS]
    w["V-6 対照"] = {"word": "当たり" if (c0[0] >= LINES["V-6c"] and max(c1) <= LINES["A-1"]) else "外れ",
                   "nu0": c0, "nu005": c1}
    ok2 = {}
    for f, (op, x) in LINES["A-2"].items():
        ok2[f] = (a2[f] <= x) if op == "<=" else (a2[f] >= x)
    w["A-2"] = {"word": "当たり" if all(ok2.values()) else "外れ", "values": {f: a2[f] for f in FORMS}, "per_form": ok2,
                "D": D_A2}
    lo, hi = LINES["A-3"]["ratio"]
    vlo, vhi = LINES["A-3"]["value"]
    per = {}
    for f in FORMS:
        r = a3[f]
        rv = [x / y for x, y in zip(r["diffs"], D_A3[f])]
        per[f] = {"ratios": r["ratios"], "over_D": rv,
                  "ok": all(lo <= x <= hi for x in r["ratios"]) and all(vlo <= x <= vhi for x in rv)}
    w["A-3"] = {"word": "当たり" if all(p["ok"] for p in per.values()) else "外れ", "per_form": per}
    dv = max(a3[f]["div_max"] for f in FORMS)
    mm = max(a3[f]["mom_max"] for f in FORMS)
    w["A-5"] = {"word": "当たり" if (dv <= LINES["A-5"] and mm <= LINES["A-5"]) else "外れ", "div_max": dv, "mom_max": mm}
    return w
