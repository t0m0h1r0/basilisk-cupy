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


# ---------------------------------------------------------------- V rows (D #518 79.5, head fd41560; #518 7462476643)
V1_N, V1_SEED = 12, 1
D_V1 = {"s": 4.0e-18, "c": 8.102217e-03, "Fmax": 2.351056, "q2": 249.167360}
V4_NS, V4_STEPS, V4_PREMISE = (16, 24, 32), 4096, (32, 2048)
D_V4 = {"s": {16: 1.361849e-06, 24: 1.195691e-07, 32: 2.132152e-08, "slopes": (6.000, 5.993), "premise_e": 2.159619e-08,
              "premise": 0.0129, "roundoff": 2.5e-05},
        "c": {16: 2.726174e-06, 24: 2.300193e-07, 32: 4.020853e-08, "slopes": (6.098, 6.063), "premise_e": 4.048329e-08,
              "premise": 0.0068, "roundoff": 1.3e-05}}
V7_N, V7_OMEGA, V7_STEPS = 12, 20.0, (16, 32, 64, 128)
V7_F1 = {"amp": 1.0, "mean": (0.0, 0.0), "ph": (2.1, 1.3)}
D_V7 = {"stage": (8.3393e-04, 2.0634e-04, 5.1325e-05), "start": (6.0839e-03, 3.0181e-03, 1.5223e-03)}
ROUND_PER_STEP = 1.3e-16
LINES.update({"V-1": {"s": ("<=", 1e-12), "c": (">=", 1e-3)},
              "V-4": {"value": (0.9, 1.1), "slope": (5.7, 6.3), "premise": 0.10, "roundoff": 1e-3},
              "V-7": {"stage": (3.7, 4.3), "start": (1.7, 2.3), "value": (0.9, 1.1)}})
DEGEN = 1e-11
VALID_FACTOR = 10.0                                       # the 1/10 rule (#422 7455736701)


def v1_rows():
    n = V1_N
    O = ops(n)
    rng = np.random.default_rng(V1_SEED)
    q = rng.standard_normal(2 * n * n)
    F = project(O, rng.standard_normal(2 * n * n))
    sc = float(q @ q) * float(np.abs(F).max()) * n
    out = {"Fmax": float(np.abs(F).max()), "q2": float(q @ q)}
    for tr in ("s", "c"):
        out[tr] = abs(float(q @ (adv(O, F, tr) @ q))) / sc
    return out


def v1_word(r):
    ok = {tr: (r[tr] <= x if op == "<=" else r[tr] >= x) for tr, (op, x) in LINES["V-1"].items()}
    return {"word": "当たり" if all(ok.values()) else "外れ", "values": {k: r[k] for k in ("s", "c")}, "per": ok,
            "Fmax": r["Fmax"], "q2": r["q2"], "D": D_V1}


def v4_runs():
    return [(n, V4_STEPS, tr) for tr in ("s", "c") for n in V4_NS] + [(V4_PREMISE[0], V4_PREMISE[1], tr) for tr in ("s", "c")]


def valid_line(steps):
    """The run's validity line for the divergence and the total momentum (F #581 7462783156; #422 7462776484): the
    roundoff accumulates with the number of steps, so the line is the larger of the short runs' 1e-12 (A-5) and 10 x
    #566's roundoff estimate 1.3e-16 x steps (the 1/10 rule, #422 7455736701) -- written from those formulas before the
    rerun, not from the values seen (1.0e-12 .. 1.4e-12)."""
    return max(LINES["A-5"], VALID_FACTOR * ROUND_PER_STEP * steps)


def valid_precheck(steps_list):
    """Before any run: line / roundoff estimate >= 10 for every run's step count. Returns (ok, rows)."""
    rows = {str(s): valid_line(s) / (ROUND_PER_STEP * s) for s in steps_list}
    return all(x >= VALID_FACTOR for x in rows.values()), rows


def v4_word(r, tr):
    """r: {(n, steps, tr): run record}. The words of V-4 for one form (main "s", control "c")."""
    L, D = LINES["V-4"], D_V4[tr]
    rec = [r.get((n, V4_STEPS, tr)) for n in V4_NS]
    pre = r.get((V4_PREMISE[0], V4_PREMISE[1], tr))
    if any(x is None for x in rec) or pre is None:
        return {"word": "確かめられない（本が欠けている）"}
    if any(x["div_max"] > valid_line(x["steps"]) or x["mom_max"] > valid_line(x["steps"]) for x in rec + [pre]):
        return {"word": "確かめられない（本が無効）"}
    es = [x["error"] for x in rec]
    if min(es) < DEGEN:
        return {"word": "確かめられない（退化）", "errors": es}
    pr = (pre["error"] - es[-1]) / es[-1]
    ro = ROUND_PER_STEP * V4_STEPS / es[-1]
    sl = [math.log(es[i] / es[i + 1]) / math.log(V4_NS[i + 1] / V4_NS[i]) for i in (0, 1)]
    rt = [x / D[n] for x, n in zip(es, V4_NS)]
    out = {"errors": es, "premise_signed": pr, "roundoff": ro, "slopes": sl, "over_D": rt,
           "D": {str(k): v for k, v in D.items()}}
    if abs(pr) > L["premise"]:
        out["word"] = "確かめられない（前提：時間の誤差）"
    elif ro > L["roundoff"]:
        out["word"] = "読めない（前提：丸めの積もり）"
    else:
        ok = all(L["slope"][0] <= x <= L["slope"][1] for x in sl) and all(L["value"][0] <= x <= L["value"][1] for x in rt)
        out["word"] = "当たり" if ok else "外れ"
    return out


def v7_march(steps, when):
    """S-a, the time-varying field F(t) = F0 + cos(Omega t) F1 (N = 12, nu = 0.05, no force, u0 = u_exact(0)); the
    field taken at the stage times ("stage") or at the step's start ("start")."""
    n = V7_N
    O = ops(n)
    F0 = field(n)
    xu, yu, xv, yv = pts(n)
    a, ph = V7_F1["amp"], V7_F1["ph"]
    F1 = project(O, np.concatenate([(a * np.sin(KW * xu + ph[0]) * np.cos(KW * yu + ph[1])).ravel(),
                                    (-a * np.cos(KW * xv + ph[0]) * np.sin(KW * yv + ph[1])).ravel()]))
    AV = NU * O["L"]
    tau = T_END / steps
    u = u_exact(n, 0.0)
    gt = GAM * tau
    div = 0.0
    for k in range(steps):
        t = k * tau
        t1, t2 = (t + gt, t + tau) if when == "stage" else (t, t)
        A1 = AV - adv(O, F0 + math.cos(V7_OMEGA * t1) * F1, "s")
        A2 = A1 if t2 == t1 else AV - adv(O, F0 + math.cos(V7_OMEGA * t2) * F1, "s")
        U1 = Saddle(O, A1, gt)(u)
        K1 = (U1 - u) / gt
        u = Saddle(O, A2, gt)(u + (1 - GAM) * tau * K1)
        div = max(div, float(np.abs(O["D"] @ u).max()))
    return u, div, float(np.abs(F1).max())


def v7_rows():
    out = {}
    for when in ("stage", "start"):
        res = [v7_march(s, when) for s in V7_STEPS]
        d = [float(np.abs(res[i][0] - res[i + 1][0]).max()) for i in range(3)]
        out[when] = {"diffs": d, "ratios": [d[0] / d[1], d[1] / d[2]], "div_max": max(x[1] for x in res),
                     "F1max": res[0][2]}
    return out


def v7_word(r):
    L = LINES["V-7"]
    per = {}
    for when in ("stage", "start"):
        lo, hi = L[when]
        rv = [x / y for x, y in zip(r[when]["diffs"], D_V7[when])]
        per[when] = {"ratios": r[when]["ratios"], "over_D": rv,
                     "ok": all(lo <= x <= hi for x in r[when]["ratios"]) and all(L["value"][0] <= x <= L["value"][1] for x in rv)}
    return {"word": "当たり" if all(p["ok"] for p in per.values()) else "外れ", "per": per}


# ---------------------------------------------------------------- predictions (D's text and A's reading apart)
D_HEAD = "fd41560"
PRED = {
    "V-1": {"D": "79.5 V-1／#518 7462476643 の 4：default_rng(1) から q（2N² 個）、続けて運ぶ場の元（2N² 個、離散の射影に掛ける）。N = 12。"
                 "|qᵀN q| ÷ (‖q‖² ‖F‖_∞/h)：歪対称は丸め（台本 4.0e-18。線 ≤ 1e-12）、保存は 8.102217e-03（線 ≥ 1e-3）。"
                 "照らしの値 ‖F‖_∞ = 2.351056、‖q‖² = 249.167360",
            "A": "同じ取り方で、歪対称 ≤ 1e-12 かつ保存 ≥ 1e-3。照らしの値も記録"},
    "V-2・V-3・A-5": {"D": "79.5 V-2・V-3、86.2 A-5：運動量の総量の変化（力を除く）、離散の発散：丸め。堅い",
                      "A": "A-3 の本（4 つの時間の形）の全てのステップで max|D u| ≤ 1e-12、h²Σu・h²Σv の絶対値 ≤ 1e-12（始めは 0、右辺の総和は丸め）"},
    "V-4": {"D": "#518 7462476643 の 1（79.5 節、head fd41560）：S-a・4096 ステップ、N = 16・24・32。主（歪対称）1.361849e-06・"
                 "1.195691e-07・2.132152e-08、傾き 6.000・5.993。対照（保存）2.726174e-06・2.300193e-07・4.020853e-08、6.098・6.063。"
                 "線：台本の 0.9〜1.1 倍、傾き 6 ± 0.3。前提（時間の誤差）N = 32 の 2048 と 4096 ステップの差 ÷ 後者：+0.0129／+0.0068"
                 "（2048 ステップの誤差 2.159619e-08／4.048329e-08）、線 ≤ 0.10（外れたら読まない）。前提（丸めの積もり）"
                 "1.3e-16 × 4096 ÷ e(32)：2.5e-05／1.3e-05、線 ≤ 1e-3",
            "A": "形ごとに：e(N) ÷ 台本の値が 3 つとも [0.9, 1.1]、傾き 2 つが [5.7, 6.3]。前提 2 つ（|e(32, 2048) − e(32, 4096)| ÷ e(32, 4096) "
                 "≤ 0.10、1.3e-16 × 4096 ÷ e(32, 4096) ≤ 1e-3）のどちらかが外れたら読まない"},
    "V-5": {"D": "#518 7462476643 の 2：V-5 は A-3 の S-a の行（逐次の差 2.1048e-05・5.2434e-06・1.3089e-06、比 4.014・4.006。線 [3.7, 4.3]）",
            "A": "A-3 の S-a の行の語をそのまま使う"},
    "A-1・V-6": {"D": "86.2 A-1：力の無い時の、ステップごとの質量のノルムの比（ν = 0・0.05、CFL = 0.5・5・50。CFL = 運ぶ場の最大 × Δt × N）："
                      "(A3)・(A1m)・S-b・S-a とも ≤ 1 + 1e-12。79.5 V-6：対照（保存）は ν = 0 で 1 を超える（CFL 0.5 で +1.2e-2 の程度）。"
                      "ν = 0.05 では超えない",
                 "A": "N = 12、歪対称：1 ステップの写像（発散 0 の空間の上）の 2 ノルム − 1 が、4 つの形 × ν 2 つ × CFL 3 つの全てで ≤ 1e-12。"
                      "対照（保存・S-a）：ν = 0・CFL 0.5 で ≥ 1e-3、ν = 0.05 の CFL 3 つで ≤ 1e-12"},
    "A-2": {"D": "86.2 A-2：硬い粘性のモード（v の点で v = (−1)^i〔i は x の番号〕、u = 0、右辺 0、Δt = 1e3 h²/ν）の 1 ステップ後のノルム ÷ "
                 "始めのノルム：(A3) 1.27e-06、(A1m) 0.9996、S-b 5.01e-04、S-a 5.01e-04。線 (A3) ≤ 1e-4、S-b・S-a ≤ 1e-2、(A1m) ≥ 0.99",
            "A": "同じ配置（N = 12）で、4 つの形がそれぞれの線を満たす"},
    "A-3": {"D": "86.2 A-3：ステップ数 8・16・32・64 の、t = T の解の逐次の差（両成分の最大）。(A3) 6.7849e-04・1.7012e-04・4.2561e-05、"
                 "(A1m) 8.4088e-05・2.0924e-05・5.2249e-06、S-b 4.1237e-05・1.0215e-05・2.5436e-06、S-a 2.1048e-05・5.2434e-06・1.3089e-06。"
                 "比は全て [3.7, 4.3]。差の値は、台本の 0.9〜1.1 倍",
            "A": "N = 12、4 つの形のそれぞれで、比 2 つが [3.7, 4.3]、差 3 つが台本の [0.9, 1.1] 倍"},
    "V-7": {"D": "#518 7462476643 の 3（対照の行）：N = 12、ν = 0.05、右辺 0、始めの値＝製造解の t = 0、T = 0.25、S-a。F(t) = F₀ + cos(Ωt)F₁、"
                 "Ω = 20、F₁＝振幅 1・平均 (0, 0)・位相 (2.1, 1.3) の場（離散の射影に 1 回掛ける。最大 0.9999）。逐次の差（16・32・64・128 ステップ）："
                 "段の時刻 8.3393e-04・2.0634e-04・5.1325e-05（比 4.042・4.020、線 [3.7, 4.3]）、ステップの始め 6.0839e-03・3.0181e-03・"
                 "1.5223e-03（比 2.016・1.983、線 [1.7, 2.3]）、差は 0.9〜1.1 倍",
            "A": "2 つの取り方のそれぞれで、比 2 つがその線、差 3 つが台本の [0.9, 1.1] 倍"},
    "退化": {"D": "誤差が 1e-11 より小さい本は読まない", "A": "V-4 の誤差のどれかが 1e-11 未満なら、その形の語を読まない"},
}


# ---------------------------------------------------------------- tool rows
K4_N, K4_STEPS = 12, 64
E_K4 = {"S-a": 7.801063e-06, "S-b": 8.068748e-06, "A1m": 8.875112e-06, "A3": 2.028913e-05}   # E #580 7462633380
TOOL_LINES = {"K1": 1e-12, "K2": 1e-10, "K3_T6": (8.9e-5, 9.2e-5), "K3_iota_slope": 0.3, "K4": 1e-6, "S1": 1e-3}


def _rk(At, b, M, t):
    s, m = len(b), M.shape[0]
    K = np.linalg.solve(np.eye(s * m) - t * np.kron(At, M), np.kron(np.ones((s, 1)), M))
    return np.eye(m) + t * sum(b[i] * K[i * m:(i + 1) * m] for i in range(s))


def tools(verbose=True):
    ok, info = {}, {}
    # K1: the saddle steppers' one-step maps = the projected Runge-Kutta maps (Z^T A Z), N = 8, nu = 0.05, CFL 1
    n = 8
    O, AV, AT, F = parts(n)
    Z = sla.null_space(O["D"])
    av, at = Z.T @ AV @ Z, Z.T @ AT @ Z
    g = GAM
    tab = {"S-a": (np.array([[g, 0], [1 - g, g]]), np.array([1 - g, g])),
           "S-b": (np.array([[g, 0], [1 - 2 * g, g]]), np.array([0.5, 0.5])), "MID": (np.array([[0.5]]), np.array([1.0]))}
    tau = cfl_tau(n, 1.0, F)
    ref = {"S-a": _rk(*tab["S-a"], av + at, tau), "S-b": _rk(*tab["S-b"], av + at, tau), "A1m": _rk(*tab["MID"], av + at, tau)}
    Rv = _rk(*tab["S-a"], av, tau / 2)
    ref["A3"] = Rv @ _rk(*tab["MID"], at, tau) @ Rv
    w = 0.0
    for f in FORMS:
        Z2, P = one_step_map(n, f, NU, tau)
        w = max(w, float(np.abs(Z.T @ Z2 @ P @ Z2.T @ Z - ref[f]).max()))
    ok["K1"], info["K1"] = w <= TOOL_LINES["K1"], w
    # K2: a uniform field: N_s = N_c = N_a (lemma 112-1, point values)
    m = n * n
    Fu = np.concatenate([np.full(m, W_MEAN[0]), np.full(m, W_MEAN[1])])
    Nc, Na, Ns = adv(O, Fu, "c"), adv(O, Fu, "a"), adv(O, Fu, "s")
    k2 = max(float(np.abs(Nc - Na).max()), float(np.abs(Nc - Ns).max())) / float(np.abs(Nc).max())
    ok["K2"], info["K2"] = k2 <= TOOL_LINES["K2"], k2
    # K3: the pieces' known answers (D's T1): delta's symbol / (2 i sin(theta/2)/h) vs (theta/2)/sin(theta/2), / theta^6 in
    # [8.9e-5, 9.2e-5] (N = 64, m = 1..4); iota_v = iota_c^T and delta_cv = -delta_vc^T as used; iota's error slope 6 +- 0.3
    nn = 64
    th = 2 * np.pi * np.arange(1, 5) / nn
    sd = np.fft.fft(CS.delta_vc(nn)[:, 0])[1:5]
    r6 = (np.abs(sd) / (nn * 2 * np.sin(th / 2)) - (th / 2) / np.sin(th / 2)) / ((th / 2) / np.sin(th / 2)) / th ** 6
    si = np.abs(np.fft.fft(CS.iota_c(nn)[:, 0]))
    sl = math.log(abs(si[4] - 1) / abs(si[2] - 1)) / math.log(2.0)
    k3 = bool(TOOL_LINES["K3_T6"][0] <= r6.min() and r6.max() <= TOOL_LINES["K3_T6"][1]
              and abs(sl - 6) <= TOOL_LINES["K3_iota_slope"])
    ok["K3"], info["K3"] = k3, {"T6_ratio": [float(r6.min()), float(r6.max())], "iota_slope": sl}
    # K4 (E #580 7462633380): the forced run's known answer -- the errors at N = 12, 64 steps of the four forms from E's
    # independent solver (its own delta / iota / D2 from Chu-Fan's coupled solve, its own point layout and forms, a
    # saddle solve per stage; not the library, not this file): sees the transport's sign, the forcing (coefficient and
    # stage times), the projection of the field and the pressure's sign, which K1 (no force, the same parts) cannot
    k4 = {f: march(K4_N, K4_STEPS, f)["error"] for f in FORMS}
    k4r = max(abs(k4[f] / E_K4[f] - 1.0) for f in FORMS)
    ok["K4"], info["K4"] = k4r <= TOOL_LINES["K4"], {"errors": k4, "max_rel": k4r}
    # G1 / G2: the gate
    for key, f, need in (("G1", CS.delta_vc, CLASS_STAGGER), ("G2", CS.iota_c, CLASS_STAGGER)):
        with OC.trace() as tr:
            OC.call(f, 16)
        rec = OC.space_record(tr)
        st = OC.gate_space(rec, need)[0]
        ok[key], info[key] = st == "OK" and rec["space_operator_class"] == need, rec["space_operator_class"]
    with OC.trace() as tr:
        ccd_d2(16)
    rec = OC.space_record(tr)
    ok["G3"], info["G3"] = OC.gate_space(rec, "CCD")[0] == "OK" and rec["space_operator_class"] == "CCD", rec["space_operator_class"]
    # S1 (sensitivity): the energy measure sees the conservative form (V-1's measure on N = 8 with another seed)
    rng = np.random.default_rng(7)
    q = rng.standard_normal(2 * m)
    Fr = project(O, rng.standard_normal(2 * m))
    s1 = abs(float(q @ (adv(O, Fr, "c") @ q))) / (float(q @ q) * float(np.abs(Fr).max()) * n)
    ok["S1"], info["S1"] = s1 >= TOOL_LINES["S1"], s1
    if verbose:
        print("TOOLS " + " ".join("%s=%s" % (k, v) for k, v in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, default=str), flush=True)
    return ok, info


# ---------------------------------------------------------------- main
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, _ = tools()
        return 0 if all(ok.values()) else 1
    if argv[:1] == ["--v4"]:
        return main_v4(argv[1])
    out = argv[0]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 1
    t0 = time.time()
    ok, info = tools()
    if not all(ok.values()):
        json.dump({"tools": ok, "tools_info": info, "word": "読まない（道具の行）"}, open(out, "w"), ensure_ascii=False,
                  default=str, indent=1)
        print("stage=stopped (tools)", flush=True)
        return 1
    v1 = v1_rows()
    print("stage=V-1 %.0fs" % (time.time() - t0), flush=True)
    a1 = a1_rows()
    print("stage=A-1 %.0fs" % (time.time() - t0), flush=True)
    a2 = a2_rows()
    a3 = a3_rows()
    print("stage=A-3 %.0fs" % (time.time() - t0), flush=True)
    r4 = {}
    for k in v4_runs():
        r = march(k[0], k[1], "S-a", tr=k[2])
        r4[k] = r
        print("run=V4_%s_n%d_s%d %.0fs" % (k[2], k[0], k[1], time.time() - t0), flush=True)
    v7 = v7_rows()
    w = a_words(a1, a2, a3)
    w["V-5"] = {"word": "当たり" if a3["S-a"]["ratios"] and all(LINES["A-3"]["ratio"][0] <= x <= LINES["A-3"]["ratio"][1]
                                                             for x in a3["S-a"]["ratios"]) else "外れ",
                "ratios": a3["S-a"]["ratios"], "diffs": a3["S-a"]["diffs"]}
    w["V-1"] = v1_word(v1)
    w["V-4 主"] = v4_word(r4, "s")
    w["V-4 対照"] = v4_word(r4, "c")
    w["V-7"] = v7_word(v7)
    res = {"tools": ok, "tools_info": info, "words": w, "A1_rows": a1, "A2_rows": a2,
           "A3_rows": a3, "V1_rows": v1, "V4_runs": {"%s_n%d_s%d" % (k[2], k[0], k[1]): v for k, v in r4.items()},
           "V7_rows": v7, "pred": PRED, "lines": LINES, "d_head": D_HEAD, "seconds": time.time() - t0,
           "note": "2 次元の輸送の組み立て（積・N_s・N_c）は、門が機械で読む物ではない（道具の行 K1・K2・V-1 で確かめる）"}
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, v["word"]) for k, v in sorted(w.items())), flush=True)
    print("stage=done", flush=True)
    return 0


def main_v4(out):
    """F #581 7462783156: the V-4 runs only (8 runs), with the validity line valid_line; the reading lines unchanged."""
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 1
    t0 = time.time()
    ok, info = tools()
    steps_all = sorted({k[1] for k in v4_runs()})
    pre_ok, pre_rows = valid_precheck(steps_all)
    print("PRECHECK line/roundoff " + " ".join("steps=%s:%.1f" % kv for kv in pre_rows.items()) + " ok=%s" % pre_ok, flush=True)
    if not (all(ok.values()) and pre_ok):
        json.dump({"tools": ok, "tools_info": info, "precheck": pre_rows, "word": "読まない（道具の行か、流す前の確かめ）"},
                  open(out, "w"), ensure_ascii=False, default=str, indent=1)
        print("stage=stopped (tools or precheck)", flush=True)
        return 1
    r4 = {}
    for k in v4_runs():
        r4[k] = march(k[0], k[1], "S-a", tr=k[2])
        print("run=V4_%s_n%d_s%d %.0fs" % (k[2], k[0], k[1], time.time() - t0), flush=True)
    w = {"V-4 主": v4_word(r4, "s"), "V-4 対照": v4_word(r4, "c")}
    res = {"tools": ok, "tools_info": info, "precheck": pre_rows, "valid_lines": {str(s): valid_line(s) for s in steps_all},
           "words": w, "V4_runs": {"%s_n%d_s%d" % (k[2], k[0], k[1]): v for k, v in r4.items()},
           "pred": {k: PRED[k] for k in ("V-4", "退化")}, "lines": LINES, "d_head": D_HEAD, "seconds": time.time() - t0,
           "note": "V-4 だけの流し直し（F #581 7462783156）。読む線は #580 のまま。無効の判定の線だけ valid_line に直した"}
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, v["word"]) for k, v in sorted(w.items())), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
