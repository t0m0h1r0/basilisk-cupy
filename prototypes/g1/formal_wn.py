"""#268 G1 W-n (no-slip walls; F 12-02 on #468): the y-direction viscous closure of design/268_g1_wall_closure.md
section 8 with the 6/3 SBP pair, the manufactured solution of note 163 (third draft, 86ddb49):
  psi = sin(kx) g(y) e^{-t}, g = y^2 (1 - y)^2 e^y;  u = sin(kx) g'(y) e^{-t}, v = -k cos(kx) g(y) e^{-t},
  p = 0.5 sin(kx) sin(ky) e^{-t};  f = u_t - nu Lap u + grad p.
Closure (design 8.1, wall data 0): L_u = -D_vc H_v^{-1} D_vc^T H_c (u at the centres), L_v = (D_cv D_vc) on the interior
vertices (v = 0 on the walls). Everything else as W-s (formal.run_W): x candidate (a) with Pade viscosity, the SBP
divergence / adjoint gradient, the border only at kx = 0. Kept apart from formal.py (a running job imports it).
"""

from __future__ import annotations

import math
import time

import numpy as np
from numpy.polynomial import polynomial as Pn

from prototypes.g1 import sbp63
from prototypes.g1 import walls_sbp as WS
from prototypes.g1.formal import GAM, K, NU, T_END, _avc, _avs

_P = Pn.polymul(Pn.polymul([0, 0, 1], [1, -1]), [1, -1])          # y^2 (1 - y)^2


def g_deriv(y, m):
    """d^m/dy^m of P(y) e^y = sum_j C(m, j) P^(j)(y) e^y."""
    out = 0.0
    for j in range(m + 1):
        out = out + math.comb(m, j) * Pn.polyval(y, Pn.polyder(_P, j) if j else _P)
    return out * np.exp(y)


def fields(n, t, part):
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    yc = ((np.arange(n) + 0.5) * h)[None, :]
    yv = (np.arange(1, n) * h)[None, :]
    e = math.exp(-t)
    su = _avs(K, i - h / 2, i + h / 2)                # sin(kx) averaged over the dual cell of face i
    cv = _avc(K, i, i + h)                            # cos(kx) averaged over cell i
    qu = su * g_deriv(yc, 1) * e
    qv = -K * cv * g_deriv(yv, 0) * e
    if part == "q":
        return qu, qv
    c = -1.0 + NU * K * K
    fu = su * (c * g_deriv(yc, 1) - NU * g_deriv(yc, 3)) * e + 0.5 * K * e * _avc(K, i - h / 2, i + h / 2) * np.sin(K * yc)
    fv = -K * cv * (c * g_deriv(yv, 0) - NU * g_deriv(yv, 2)) * e + 0.5 * K * e * _avs(K, i, i + h) * np.cos(K * yv)
    return fu, fv


def y_visc(n):
    Dcv, Dvc, Hv, Hc, l, r = sbp63.ops(n)
    Lu = -Dvc @ np.linalg.solve(Hv, Dvc.T @ Hc)
    Lv = (Dcv @ Dvc)[1:n, 1:n]
    return Lu, Lv


def build(n, b, border_all=False):
    WS.ops = sbp63.ops
    h = 1.0 / n
    th = 2 * np.pi * np.fft.fftfreq(n)
    d2x = -4 * np.sin(th / 2) ** 2
    Tx = 1.0 / (1.0 + d2x / 24.0)
    Lx = (d2x / h ** 2) / (1.0 + d2x / 12.0)
    Dx = (np.exp(1j * th) - 1.0) / h
    Dy, Gy, _, _, _, _, _ = WS.y_ops(n)
    Luy, Lvy = y_visc(n)
    m = n - 1
    out, divop = [], []
    for kx in range(n):
        Au = (1 - b * NU * Lx[kx]) * np.eye(n) - b * NU * Luy
        Av = (1 - b * NU * Lx[kx]) * np.eye(m) - b * NU * Lvy
        Cu = Dx[kx] * Tx[kx] * np.eye(n)
        C = np.hstack([Cu, Dy])
        Gm = np.vstack([-np.conj(Cu).T, Gy])
        A = np.zeros((3 * n, 3 * n), complex)
        A[:n, :n] = Au
        A[n:2 * n - 1, n:2 * n - 1] = Av
        A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * Gm
        A[2 * n - 1:3 * n - 1, :2 * n - 1] = C
        if kx == 0 or border_all:
            A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0
            A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0
        else:
            A[3 * n - 1, 3 * n - 1] = 1.0
        out.append(np.linalg.inv(A))
        divop.append(C)
    return out, divop


def run(n, steps, xp_name="cupy"):
    xp = __import__(xp_name)
    dt = T_END / steps
    gd = GAM * dt
    t0 = time.time()
    inv, C = build(n, gd)
    m = 2 * n - 1
    Ai = xp.asarray(np.stack([a[:m, :m] for a in inv]))
    Cg = xp.asarray(np.stack(C))
    del inv
    qu, qv = fields(n, 0.0, "q")
    Q = xp.asarray(np.concatenate([np.fft.fft(qu, axis=0), np.fft.fft(qv, axis=0)], axis=1))

    def Fq(t):
        fu, fv = fields(n, t, "f")
        return xp.asarray(np.concatenate([np.fft.fft(fu, axis=0), np.fft.fft(fv, axis=0)], axis=1))
    solve = lambda R: xp.matmul(Ai, R[:, :, None])[:, :, 0]      # noqa: E731
    div = 0.0
    for s in range(steps):
        t = s * dt
        U1 = solve(Q + gd * Fq(t + gd))
        k1 = (U1 - Q) / gd
        Q = solve(Q + (1 - GAM) * dt * k1 + gd * Fq(t + dt))
        d = xp.fft.ifft(xp.matmul(Cg, Q[:, :, None])[:, :, 0], axis=0).real
        div = max(div, float(xp.abs(d).max()))
    Qh = Q.get() if hasattr(Q, "get") else Q
    uu, vv = np.fft.ifft(Qh[:, :n], axis=0).real, np.fft.ifft(Qh[:, n:], axis=0).real
    ex = fields(n, T_END, "q")
    eu, ev = np.abs(uu - ex[0]), np.abs(vv - ex[1])
    return {"group": "Wn", "sol": "noslip", "n": n, "steps": steps, "error": float(max(eu.max(), ev.max())),
            "error_near_walls": float(max(np.concatenate([eu[:, :2], eu[:, -2:]], 1).max(),
                                          np.concatenate([ev[:, :2], ev[:, -2:]], 1).max())),
            "div_max": div, "seconds": time.time() - t0, "field": (uu, vv)}


def checks():
    """Before the runs: the solution (divergence-free, no-slip: exact), the closure (design 8.1's symmetry and
    negativity), GPU vs numpy, the border (lambda)."""
    out = {}
    y = np.linspace(0, 1, 11)
    out["g_walls"] = [float(abs(g_deriv(np.array([0.0, 1.0]), m)).max()) for m in (0, 1)]   # g = g' = 0 at the walls
    for n in (32, 64):
        Dcv, Dvc, Hv, Hc, l, r = sbp63.ops(n)
        Lu, Lv = y_visc(n)
        HL = Hc @ Lu
        Hv_i = Hv[1:n, 1:n]
        HLv = Hv_i @ Lv
        out["sym_n%d" % n] = {"Hc_Lu": float(np.abs(HL - HL.T).max() / np.abs(HL).max()),
                              "Hv_Lv": float(np.abs(HLv - HLv.T).max() / np.abs(HLv).max()),
                              "max_eig_Lu": float(np.linalg.eigvals(Lu).real.max()),
                              "max_eig_Lv": float(np.linalg.eigvals(Lv).real.max())}
    for n in (16, 32):
        a, b = run(n, 8, "cupy"), run(n, 8, "numpy")
        out["gpu_vs_numpy_n%d" % n] = max(float(np.abs(a["field"][q] - b["field"][q]).max() / np.abs(b["field"][q]).max())
                                          for q in (0, 1))
    inv, C = build(32, 0.01)
    rng = np.random.default_rng(0)
    lam = max(abs((inv[k] @ np.concatenate([rng.standard_normal(63), np.zeros(33)]))[-1]) for k in range(32))
    out["border_lambda_n32"] = float(lam)
    return out
