"""#145 F (B 7459396278 の順の (b)): the smooth-density stage of D's #518 86.1 (b) / 86.3 -- no interface, a uniform
advecting velocity W = (1, 0.5), the density rho(x, y, t) = rho0(x - t, y - 0.5 t), rho0 = exp(c sin(Kx + 0.7)
cos(Ky + 0.3)), c = ln(ratio) / 2; the time form is an argument ((A1m), (A3) main, (A2):S-b control).

Space: the operators of prototypes/g1/advect_steady (D's 79.1: delta_vc = D0 T6 and iota_c through the gate --
"CCD から導いた作用素" -- and the library's CCD D2 -- "CCD"); N_s the skew-symmetric form, N_c the conservative form.
The mass flux F(t) = (rho W_x at the u points, rho W_y at the v points) (analytic rho). The discrete mass is advanced with
the momentum's operator: m_{n+1} = m_n - tau N_c(F(t_n + tau/2)) 1, m_0 = rho0 at the points.
Time (D's 86.1 (b); A's form: velocity and pressure, stage by stage, a saddle system per stage):
  A1m  S (s_{n+1} u_hat - s_n u_n) / tau = (-N_s(F_mid) + mu L) u_tilde - G p + f(t_mid), D u_tilde = 0,
       u_tilde = (s_n u_n + s_{n+1} u_hat) / (s_n + s_{n+1}), S = (s_n + s_{n+1}) / 2, s = sqrt(m); then u_{n+1} =
       u_hat - m_{n+1}^{-1} G q with D u_{n+1} = 0 (the projection in the m_{n+1} inner product).
  A3   (1) the mass m_n frozen: S-a with tau / 2 on m_n u' = mu L u - G p, D u = 0 (no force); (2) A1m with mu = 0 (the
       force here); (3) as (1) with m_{n+1}.
  A2:S-b (control) S-b on g = s u with the ANALYTIC density's sqrt at the stage times: S_i U_i = g_n + tau sum_j a_ij K_j,
       K_i = S_i^{-1}[(-N_s(F_i) + mu L) U_i - G p_i + f_i], D U_i = 0; g_{n+1} = g_n + tau sum b_i K_i; then the projection
       with the analytic m_{n+1}. (The stages are lower triangular: solved one after the other.)
Solution: u = e^{-t}(sin Kx cos Ky, -cos Kx sin Ky), p = 0, f = rho (u_t + (W . grad) u) - mu Lap u (analytic, points).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

from prototypes.g1 import advect_steady as AS

KW, T_END, GAM = AS.KW, AS.T_END, AS.GAM
W = (1.0, 0.5)
MU = 0.05
ARRS = ("A1m", "A3", "A2:S-b")


def rho_pts(n, t, c):
    xu, yu, xv, yv = AS.pts(n)
    r0 = lambda x, y: np.exp(c * np.sin(KW * (x - W[0] * t) + 0.7) * np.cos(KW * (y - W[1] * t) + 0.3))   # noqa: E731
    return np.concatenate([r0(xu, yu).ravel(), r0(xv, yv).ravel()])


def flux_pts(n, t, c):
    r = rho_pts(n, t, c)
    m2 = n * n
    return np.concatenate([r[:m2] * W[0], r[m2:] * W[1]])


def forcing(n, t, c, mu):
    """f = rho (u_t + (W . grad) u) - mu Lap u at the points (u = e^{-t} u0)."""
    xu, yu, xv, yv = AS.pts(n)
    e = math.exp(-t)
    r = rho_pts(n, t, c)
    m2 = n * n
    out = []
    for comp, (x, y) in enumerate(((xu, yu), (xv, yv))):
        sx, cx, sy, cy = np.sin(KW * x), np.cos(KW * x), np.sin(KW * y), np.cos(KW * y)
        if comp == 0:
            u, ux, uy = sx * cy, KW * cx * cy, -KW * sx * sy
        else:
            u, ux, uy = -cx * sy, KW * sx * sy, -KW * cx * cy
        rr = (r[:m2] if comp == 0 else r[m2:]).reshape(n, n)
        out.append((rr * e * (-u + W[0] * ux + W[1] * uy) + mu * 2 * KW * KW * e * u).ravel())
    return np.concatenate(out)


def saddle(O, M, rhs, c=None):
    """Solve M U + G p = rhs, D U = 0 with sum p = 0 (M: a dense matrix)."""
    m2, mp = M.shape[0], O["D"].shape[0]
    K = np.zeros((m2 + mp + 1, m2 + mp + 1))
    K[:m2, :m2] = M
    K[:m2, m2:m2 + mp] = O["G"] if c is None else c * O["G"]
    K[m2:m2 + mp, :m2] = O["D"]
    K[m2:m2 + mp, -1] = 1.0
    K[-1, m2:m2 + mp] = 1.0
    nrhs = rhs.shape[1:] if rhs.ndim > 1 else ()
    R = np.zeros((m2 + mp + 1,) + nrhs)
    R[:m2] = rhs
    return np.linalg.solve(K, R)[:m2]


def mass_project(O, m, u):
    """u - m^{-1} G q with D (u - m^{-1} G q) = 0 (the projection in the m inner product)."""
    return saddle(O, np.diag(m), (m[:, None] * u) if u.ndim > 1 else m * u)


class Run:
    """One (b) run: grid n, density ratio, viscosity mu, steps."""

    def __init__(self, n, ratio, mu, steps):
        self.n, self.c, self.mu, self.steps, self.tau = n, 0.5 * math.log(ratio), mu, steps, T_END / steps
        self.O = AS.ops(n)
        self.L = AS.ops(n)["L"]
        one = np.ones(2 * n * n)
        ms = [rho_pts(n, 0.0, self.c)]
        for k in range(steps):
            ms.append(ms[-1] - self.tau * (AS.adv(self.O, flux_pts(n, (k + 0.5) * self.tau, self.c), "c") @ one))
        self.m = ms
        self.mmin = float(min(x.min() for x in ms) / ms[0].min())

    # ---- the pieces
    def _sa_visc(self, m, u, h):
        """S-a with step h on m u' = mu L u - G p, D u = 0 (no force), from a divergence-free u."""
        O, mu = self.O, self.mu
        M = np.diag(m) - GAM * h * mu * self.L
        cols = u.ndim > 1
        mm = m[:, None] if cols else m
        U1 = saddle(O, M, mm * u)
        K1 = (U1 - u) / (GAM * h)                                # m K1 = mu L U1 - G p1
        return saddle(O, M, mm * (u + (1 - GAM) * h * K1))

    def _mid(self, k, u, mu, force):
        """A1m from u_n (divergence-free) with masses m_k, m_{k+1}; mu = the viscosity in this part."""
        O, tau, n = self.O, self.tau, self.n
        s0, s1 = np.sqrt(self.m[k]), np.sqrt(self.m[k + 1])
        S = 0.5 * (s0 + s1)
        t = (k + 0.5) * tau
        LV = -AS.adv(O, flux_pts(n, t, self.c), "s") + mu * self.L
        Bd = s1 / (s0 + s1)
        a0w = s0 / (s0 + s1)
        cols = u.ndim > 1
        col = (lambda v: v[:, None]) if cols else (lambda v: v)       # noqa: E731
        # unknowns u_hat, p:  diag(S s1 / tau) u_hat - LV B u_hat + G p = S s0 u / tau + LV (a0w u) + f;  D B u_hat = -D a0w u
        Mx = np.diag(S * s1 / tau) - LV * Bd[None, :]
        rhs = col(S * s0 / tau) * u + LV @ (col(a0w) * u)
        if force:
            rhs = rhs + col(forcing(n, t, self.c, self.mu))
        # the constraint on u_tilde: substitute v = B u_hat (B diagonal, invertible): solve for v
        Mv = Mx / Bd[None, :]
        cons = -(O["D"] @ (col(a0w) * u))
        v = self._saddle_inhom(Mv, rhs, cons)
        uhat = v / col(Bd)
        return mass_project(O, self.m[k + 1], uhat)

    def _saddle_inhom(self, M, rhs, cons):
        """M v + G p = rhs, D v = cons (sum cons = 0 on the periodic grid), sum p = 0."""
        O = self.O
        m2, mp = M.shape[0], O["D"].shape[0]
        K = np.zeros((m2 + mp + 1, m2 + mp + 1))
        K[:m2, :m2] = M
        K[:m2, m2:m2 + mp] = O["G"]
        K[m2:m2 + mp, :m2] = O["D"]
        K[m2:m2 + mp, -1] = 1.0
        K[-1, m2:m2 + mp] = 1.0
        R = np.zeros((m2 + mp + 1,) + rhs.shape[1:])
        R[:m2] = rhs
        R[m2:m2 + mp] = cons
        return np.linalg.solve(K, R)[:m2]

    def _a2(self, k, u, force, tab="S-b"):
        """(A2): an SDIRK tableau on g = s u with the analytic density's sqrt at the stage times."""
        O, tau, n = self.O, self.tau, self.n
        t = k * tau
        if tab == "S-b":
            A = np.array([[GAM, 0.0], [1 - 2 * GAM, GAM]])
            b = np.array([0.5, 0.5])
        else:
            A = np.array([[GAM, 0.0], [1 - GAM, GAM]])
            b = np.array([1 - GAM, GAM])
        cs = A.sum(axis=1)
        s0 = np.sqrt(rho_pts(n, t, self.c))
        s1 = np.sqrt(rho_pts(n, t + tau, self.c))
        cols = u.ndim > 1
        col = (lambda v: v[:, None]) if cols else (lambda v: v)        # noqa: E731
        g = col(s0) * u
        Ks = []
        for i in range(2):
            ti = t + cs[i] * tau
            Si = np.sqrt(rho_pts(n, ti, self.c))
            LV = -AS.adv(O, flux_pts(n, ti, self.c), "s") + self.mu * self.L
            base = g + tau * sum(A[i, j] * Ks[j] for j in range(i))
            # S_i U_i = base + tau a_ii S_i^{-1}[LV U_i - G p + f]  ->  (m_i - tau a_ii LV) U_i + tau a_ii G p = S_i base + tau a_ii f
            rhs = col(Si) * base
            if force:
                rhs = rhs + tau * A[i, i] * col(forcing(n, ti, self.c, self.mu))
            Ui = saddle(O, np.diag(Si * Si) - tau * A[i, i] * LV, rhs, c=tau * A[i, i])
            Ks.append((col(Si) * Ui - base) / (tau * A[i, i]))
        g1 = g + tau * sum(b[i] * Ks[i] for i in range(2))
        return mass_project(O, s1 * s1, g1 / col(s1))

    def step(self, arr, k, u, force=False):
        if arr == "A1m":
            return self._mid(k, u, self.mu, force)
        if arr == "A3":
            h = 0.5 * self.tau
            x = self._sa_visc(self.m[k], u, h) if self.mu > 0 else u
            x = self._mid(k, x, 0.0, force)
            return self._sa_visc(self.m[k + 1], x, h) if self.mu > 0 else x
        if arr.startswith("A2:"):
            return self._a2(k, u, force, arr.split(":")[1])
        raise ValueError(arr)

    def mass_at(self, arr, k):
        """The mass at step k used by the arrangement (discrete for A1m / A3, analytic for A2)."""
        return rho_pts(self.n, k * self.tau, self.c) if arr.startswith("A2") else self.m[k]

    def march(self, arr):
        u = AS.u_exact(self.n, 0.0)
        for k in range(self.steps):
            u = self.step(arr, k, u, force=True)
        return u


def null_m(O, m):
    """An m-orthonormal basis of ker D (columns): Z with Z^T diag(m) Z = I."""
    Z = sla.null_space(O["D"])
    R = np.linalg.cholesky(Z.T @ (m[:, None] * Z))
    return Z @ np.linalg.inv(R.T)


# ---------------------------------------------------------------- readings (D's #518 86.3, head 95f06b3; #518 7464296278)
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

from prototypes import opclass as OC  # noqa: E402
from prototypes.g1 import ccd_stagger as CS  # noqa: E402

D_HEAD = "95f06b3"
N_B = 12
RUNS = ((3.0, 8), (3.0, 16), (10.0, 8), (10.0, 16))           # B-0 .. B-4: density ratio x steps
B5_STEPS = (8, 16, 32, 64)
D_B0 = {(3.0, 8): 0.991, (3.0, 16): 0.992, (10.0, 8): 0.984, (10.0, 16): 0.983}
D_B2C = {(3.0, 8): 7.506e-05, (3.0, 16): 9.390e-06, (10.0, 8): 2.694e-04, (10.0, 16): 3.864e-05}
D_B3C = {(3.0, 8): 5.891e-05, (3.0, 16): 7.597e-06, (10.0, 8): 1.204e-04, (10.0, 16): 1.555e-05}
D_B5 = {3.0: {"A1m": (2.9995e-04, 7.4629e-05, 1.8645e-05), "A3": (1.7083e-03, 4.2912e-04, 1.0735e-04),
              "A2:S-b": (3.1699e-04, 7.7871e-05, 1.9328e-05)},
        10.0: {"A1m": (5.7952e-04, 1.4370e-04, 3.5882e-05), "A3": (4.2297e-03, 1.0594e-03, 2.6446e-04),
               "A2:S-b": (6.9379e-04, 1.7051e-04, 4.2704e-05)}}
LINES = {"B-0": 0.9, "B-1": 1e-12, "B-2": 1e-10, "B-2c": (0.5, 2.0), "B-3": 1e-10, "B-4": 1e-10,
         "B-5": {"ratio": (3.7, 4.3), "value": (0.9, 1.1)}}
# K1's known answers: D's script 482_123 (B.march, head 5493da0) run by A: N = 8, mu = 0.05, 4 steps, error at T
K1_N, K1_STEPS = 8, 4
K1_D = {3.0: {"A1m": 1.563982821e-03, "A3": 8.397639470e-03, "A2:S-b": 1.561029484e-03},
        10.0: {"A1m": 3.774651290e-03, "A3": 2.346420631e-02, "A2:S-b": 4.350724861e-03}}
# K2 (E #584 7464404033): the reading quantities' known answers -- the control (A2:S-b) of the run (density ratio 3,
# 8 steps) and (10, 8) against D's table (#518 86.3, head 95f06b3); B-0 of the same runs. Relative tolerance by the
# digits D gave: 4 digits -> 1e-3, 3 digits -> 5e-3.
K2_ROWS = {(3.0, 8): {"B-0": 0.991, "B-2": 7.506e-05, "B-3": 5.891e-05, "B-4": -2.70e-07},
           (10.0, 8): {"B-0": 0.984, "B-2": 2.694e-04, "B-3": 1.204e-04, "B-4": -1.24e-06}}
K2_TOL = {"B-0": 5e-3, "B-2": 1e-3, "B-3": 1e-3, "B-4": 5e-3}
TOOL_LINES = {"K1": 1e-9, "S1": 1e-6}

PRED = {
    "B-0": {"D": "86.3 B-0：前提：離散の質量の最小 ÷ 始めの最小（全てのステップ）、線 ≥ 0.9。外れたら、その本の (A1m)・(A3) の全ての行"
                 "（B-1〜B-5）を読まない。本ごとの値 0.991・0.992・0.984・0.983（密度比 3・10 × 8・16 ステップ）",
            "A": "本ごとに mmin ≥ 0.9。外れた本は (A1m)・(A3) の B-1〜B-4 を読まない。B-5 は 8・16・32・64 ステップの 4 本のどれかが外れたら読まない"},
    "B-1": {"D": "86.3 B-1：総質量の変化 ÷ 総質量：丸め（台本 ≤ 1.9e-16）、線 ≤ 1e-12。堅い",
            "A": "本ごとに |Σm_T − Σm_0| ÷ Σm_0 ≤ 1e-12"},
    "B-2": {"D": "86.3 B-2：一様な流れ (1, 0.5)（右辺 0）から始めた 1 ステップ目の速度の乱れの最大：(A1m)・(A3) ≤ 1e-10（堅い）。対照 A2:S-b は"
                 " 7.506e-05・9.390e-06・2.694e-04・3.864e-05（台本の 0.5〜2 倍。読み）",
            "A": "本ごとに：(A1m)・(A3) の max|u₁ − (1, 0.5)| ≤ 1e-10。対照は 4 本とも台本の [0.5, 2] 倍"},
    "B-3": {"D": "86.3／#518 7464296278 の 3：始めの場＝製造解の t = 0、右辺 0、T まで。r = |Σ m_{n+1}u_{n+1} − Σ m_n u_n| ÷ (√(Σ m_n) × "
                 "√(Σ m_n(u_n² + v_n²)))（成分ごと、時刻 n）、全てのステップ・2 成分の最大。(A1m)・(A3) ≤ 1.8e-16（線 ≤ 1e-10）。"
                 "対照は記録だけ（5.891e-05・7.597e-06・1.204e-04・1.555e-05）",
            "A": "本ごとに (A1m)・(A3) の r ≤ 1e-10。対照は記録"},
    "B-4": {"D": "86.3／#518 7464296278 の 4：1 ステップの写像（g = √m u の上）の、発散 0 の空間の上の 2 ノルム − 1（質量の内積）。"
                 "4 本・全てのステップ、線 ≤ 1e-10。(A1m)・(A3) は丸め、対照は −2.70e-07〜−7.79e-08（86.3 節の表：本ごとに −2.70e-07・"
                 "−1.70e-08・−1.24e-06・−7.79e-08）",
            "A": "本ごとに、3 つの形の全てのステップで ‖diag(s_{n+1}) Φ_u Z_n‖₂ − 1 ≤ 1e-10（Z_n は m_n の内積で正規直交な ker D の基底）"},
    "B-5": {"D": "86.3 B-5（密度比 3）：(A1m) 2.9995e-04・7.4629e-05・1.8645e-05、(A3) 1.7083e-03・4.2912e-04・1.0735e-04、A2:S-b "
                 "3.1699e-04・7.7871e-05・1.9328e-05。#518 7464296278 の 5（密度比 10）：(A1m) 5.7952e-04・1.4370e-04・3.5882e-05、"
                 "(A3) 4.2297e-03・1.0594e-03・2.6446e-04、A2:S-b 6.9379e-04・1.7051e-04・4.2704e-05。比は [3.7, 4.3]、差は台本の 0.9〜1.1 倍",
            "A": "密度比ごと・形ごとに、8・16・32・64 ステップの逐次の差 3 つが台本の [0.9, 1.1] 倍、比 2 つが [3.7, 4.3]"},
}


def b2_b3_b4(r, arr):
    """One run's B-2 (uniform flow, 1 step), B-3 (momentum change, from the manufactured u(0), no force) and B-4 (the
    one-step map's norm on the divergence-free space, mass inner product, every step)."""
    O, n = r.O, r.n
    m2 = n * n
    cu = np.concatenate([np.full(m2, W[0]), np.full(m2, W[1])])
    b2 = float(np.abs(r.step(arr, 0, cu.copy()) - cu).max())
    u = AS.u_exact(n, 0.0)
    b3 = 0.0
    b4 = -9.0
    for k in range(r.steps):
        m0, m1 = r.mass_at(arr, k), r.mass_at(arr, k + 1)
        Z = null_m(O, m0)
        Phi = r.step(arr, k, Z)
        b4 = max(b4, float(np.linalg.norm(np.sqrt(m1)[:, None] * Phi, 2)) - 1.0)
        u1 = r.step(arr, k, u)
        den_g = math.sqrt(float((m0 * u * u).sum()))
        for sl in (slice(0, m2), slice(m2, 2 * m2)):
            dm = abs(float((m1[sl] * u1[sl]).sum() - (m0[sl] * u[sl]).sum()))
            b3 = max(b3, dm / (math.sqrt(float(m0[sl].sum())) * den_g))
        u = u1
    return b2, b3, b4


def run_rows():
    out = {}
    for ratio, st in RUNS:
        r = Run(N_B, ratio, MU, st)
        row = {"B-0": r.mmin, "B-1": abs(float(r.m[-1].sum() - r.m[0].sum())) / float(r.m[0].sum())}
        for arr in ARRS:
            row[arr] = dict(zip(("B-2", "B-3", "B-4"), b2_b3_b4(r, arr)))
        out[(ratio, st)] = row
    return out


def b5_rows():
    out = {}
    for ratio in (3.0, 10.0):
        runs = [Run(N_B, ratio, MU, s) for s in B5_STEPS]
        out[ratio] = {"mmin": [x.mmin for x in runs]}
        for arr in ARRS:
            us = [x.march(arr) for x in runs]
            d = [float(np.abs(us[i] - us[i + 1]).max()) for i in range(3)]
            out[ratio][arr] = {"diffs": d, "ratios": [d[0] / d[1], d[1] / d[2]]}
    return out


def words(rr, b5):
    w = {}
    ok0 = {k: v["B-0"] >= LINES["B-0"] for k, v in rr.items()}
    w["B-0"] = {"word": "当たり" if all(ok0.values()) else "外れ", "values": {"%g_%d" % k: v["B-0"] for k, v in rr.items()}}
    good = [k for k in rr if ok0[k]]

    def main_word(key, test):
        if not good:
            return {"word": "確かめられない（前提：質量）"}
        vals = {"%g_%d" % k: test(rr[k]) for k in good}
        skipped = ["%g_%d" % k for k in rr if not ok0[k]]
        return {"word": "当たり" if all(v[0] for v in vals.values()) else "外れ", "values": {k: v[1] for k, v in vals.items()},
                "not_read": skipped}
    w["B-1"] = main_word("B-1", lambda x: (x["B-1"] <= LINES["B-1"], x["B-1"]))
    w["B-2"] = main_word("B-2", lambda x: (max(x["A1m"]["B-2"], x["A3"]["B-2"]) <= LINES["B-2"],
                                          [x["A1m"]["B-2"], x["A3"]["B-2"]]))
    lo, hi = LINES["B-2c"]
    rc = {"%g_%d" % k: rr[k]["A2:S-b"]["B-2"] / D_B2C[k] for k in rr}
    w["B-2 対照"] = {"word": "当たり" if all(lo <= x <= hi for x in rc.values()) else "外れ", "over_D": rc}
    w["B-3"] = main_word("B-3", lambda x: (max(x["A1m"]["B-3"], x["A3"]["B-3"]) <= LINES["B-3"],
                                          [x["A1m"]["B-3"], x["A3"]["B-3"]]))
    w["B-3 対照（記録）"] = {"word": "記録", "values": {"%g_%d" % k: rr[k]["A2:S-b"]["B-3"] for k in rr},
                         "D": {"%g_%d" % k: v for k, v in D_B3C.items()}}
    w["B-4"] = main_word("B-4", lambda x: (max(x[a]["B-4"] for a in ARRS) <= LINES["B-4"], [x[a]["B-4"] for a in ARRS]))
    L = LINES["B-5"]
    per = {}
    for ratio, row in b5.items():
        bad0 = min(row["mmin"]) < LINES["B-0"]
        for arr in ARRS:
            key = "%g_%s" % (ratio, arr)
            if bad0 and arr != "A2:S-b":
                per[key] = {"ok": None, "why": "B-0"}
                continue
            rv = [x / y for x, y in zip(row[arr]["diffs"], D_B5[ratio][arr])]
            per[key] = {"ok": all(L["ratio"][0] <= x <= L["ratio"][1] for x in row[arr]["ratios"])
                        and all(L["value"][0] <= x <= L["value"][1] for x in rv), "ratios": row[arr]["ratios"], "over_D": rv}
    read = [p["ok"] for p in per.values() if p["ok"] is not None]
    w["B-5"] = {"word": ("当たり" if all(read) else "外れ") if read else "確かめられない（前提：質量）", "per": per}
    return w


# ---------------------------------------------------------------- tool rows
def tools(verbose=True):
    ok, info = {}, {}
    k1 = {}
    for ratio in (3.0, 10.0):
        r = Run(K1_N, ratio, MU, K1_STEPS)
        for arr in ARRS:
            e = float(np.abs(r.march(arr) - AS.u_exact(K1_N, T_END)).max())
            k1["%g_%s" % (ratio, arr)] = abs(e / K1_D[ratio][arr] - 1.0)
    ok["K1"], info["K1"] = max(k1.values()) <= TOOL_LINES["K1"], k1
    k2 = {}
    for (ratio, st), want in K2_ROWS.items():
        r = Run(N_B, ratio, MU, st)
        got = dict(zip(("B-2", "B-3", "B-4"), b2_b3_b4(r, "A2:S-b")))
        got["B-0"] = r.mmin
        for q, v in want.items():
            k2["%g_%d_%s" % (ratio, st, q)] = {"got": got[q], "D": v, "ok": abs(got[q] / v - 1.0) <= K2_TOL[q]}
    ok["K2"], info["K2"] = all(x["ok"] for x in k2.values()), k2
    r = Run(K1_N, 3.0, MU, K1_STEPS)
    s1 = b2_b3_b4(r, "A2:S-b")[1]
    ok["S1"], info["S1"] = s1 >= TOOL_LINES["S1"], s1
    for key, f, need in (("G1", CS.delta_vc, AS.CLASS_STAGGER), ("G2", CS.iota_c, AS.CLASS_STAGGER)):
        with OC.trace() as tr:
            OC.call(f, 16)
        rec = OC.space_record(tr)
        ok[key] = OC.gate_space(rec, need)[0] == "OK" and rec["space_operator_class"] == need
        info[key] = rec["space_operator_class"]
    with OC.trace() as tr:
        AS.ccd_d2(16)
    rec = OC.space_record(tr)
    ok["G3"] = OC.gate_space(rec, "CCD")[0] == "OK" and rec["space_operator_class"] == "CCD"
    info["G3"] = rec["space_operator_class"]
    if verbose:
        print("TOOLS " + " ".join("%s=%s" % (k, v) for k, v in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, default=str), flush=True)
    return ok, info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, _ = tools()
        return 0 if all(ok.values()) else 1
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
    rr = run_rows()
    print("stage=B-0..B-4 %.0fs" % (time.time() - t0), flush=True)
    b5 = b5_rows()
    print("stage=B-5 %.0fs" % (time.time() - t0), flush=True)
    w = words(rr, b5)
    res = {"tools": ok, "tools_info": info, "words": w, "rows": {"%g_%d" % k: v for k, v in rr.items()},
           "B5_rows": {"%g" % k: v for k, v in b5.items()}, "pred": PRED, "lines": LINES, "d_head": D_HEAD,
           "seconds": time.time() - t0,
           "note": "2 次元の輸送の組み立て（積・N_s・N_c）と質量の進め方は、門が機械で読む物ではない（道具の行 K1 で D の台本の値と照らす）"}
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, v["word"]) for k, v in sorted(w.items())), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
