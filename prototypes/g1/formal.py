"""#268 G1: the FORMAL verification's tools (note 163; F's decisions on #469). Nothing is run by this file until the
lines are fixed (a later commit). Groups: P (periodic, candidate (a) both ways), W (slip walls: x candidate (a), y the
6/3 SBP pair), each with M1 (the diagnoses' solution) and M2 (M1 + a (2k, k) term of amplitude 0.5).

Solution terms (A, a, b): u = A sin(ax) cos(by) e^{-t}, v = -A (a/b) cos(ax) sin(by) e^{-t} (divergence-free),
p = 0.5 A sin(ax) sin(by) e^{-t}; v = 0 and du/dy = 0 at y = 0, 1 when b is a multiple of 2 pi (slip walls).
Forcing f = u_t - nu Lap u + grad p. Representation as the diagnoses: P -- dual-volume averages in x and y; W -- averages
in x, point values in y (u, phi at the centres, v at the interior vertices).
W runs on the GPU (cupy): the per-mode stage inverses from prototypes/g1/walls_sbp.build (CPU numpy), restricted to the
(u, v) block, applied as one batched matmul per stage. Checked against the CPU version (walls_sbp.run) by `tool_check`.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from prototypes.g1 import periodic as P
from prototypes.g1 import sbp63
from prototypes.g1 import walls_sbp as WS

K, NU, T_END, GAM = P.K, P.NU, P.T_END, P.GAM
SOLUTIONS = {"M1": [(1.0, K, K)], "M2": [(1.0, K, K), (0.5, 2 * K, K)]}


def _avs(w, lo, hi):
    return (np.cos(w * lo) - np.cos(w * hi)) / (w * (hi - lo))


def _avc(w, lo, hi):
    return (np.sin(w * hi) - np.sin(w * lo)) / (w * (hi - lo))


def _fields(n, t, terms, walls, part):
    """part 'q': (u, v); part 'f': the forcing (u, v components)."""
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    e = math.exp(-t)
    if walls:
        yc = ((np.arange(n) + 0.5) * h)[None, :]
        yv = (np.arange(1, n) * h)[None, :]
        Cu = lambda b: np.cos(b * yc)               # noqa: E731  u's y factor (point)
        Sv = lambda b: np.sin(b * yv)               # noqa: E731  v's y factor
        Su = lambda b: np.sin(b * yc)               # noqa: E731  dp/dx's y factor
        Cv = lambda b: np.cos(b * yv)               # noqa: E731  dp/dy's y factor
    else:
        j = np.arange(n)[None, :] * h
        Cu = lambda b: _avc(b, j, j + h)            # noqa: E731
        Sv = lambda b: _avs(b, j - h / 2, j + h / 2)  # noqa: E731
        Su = lambda b: _avs(b, j, j + h)            # noqa: E731
        Cv = lambda b: _avc(b, j - h / 2, j + h / 2)  # noqa: E731
    U = 0.0
    V = 0.0
    for A, a, b in terms:
        qu = A * _avs(a, i - h / 2, i + h / 2) * Cu(b) * e
        qv = -A * (a / b) * _avc(a, i, i + h) * Sv(b) * e
        if part == "q":
            U, V = U + qu, V + qv
        else:
            c = -1.0 + NU * (a * a + b * b)
            pu = 0.5 * A * a * e * _avc(a, i - h / 2, i + h / 2) * Su(b)
            pv = 0.5 * A * b * e * _avs(a, i, i + h) * Cv(b)
            U, V = U + c * qu + pu, V + c * qv + pv
    return U, V


def run_P(n, steps, sol="M1"):
    terms = SOLUTIONS[sol]
    S = P.symbols(n)
    dt = T_END / steps
    qx, qy = (np.fft.fft2(a) for a in _fields(n, 0.0, terms, False, "q"))
    div = 0.0
    F = lambda t: tuple(np.fft.fft2(a) for a in _fields(n, t, terms, False, "f"))  # noqa: E731
    t0 = time.time()
    for s in range(steps):
        t = s * dt
        gd = GAM * dt
        f1 = F(t + gd)
        U1 = P.stage(S, qx + gd * f1[0], qy + gd * f1[1], gd)
        k1 = [(U1[c] - (qx, qy)[c]) / gd for c in (0, 1)]
        f2 = F(t + dt)
        qx, qy = P.stage(S, qx + (1 - GAM) * dt * k1[0] + gd * f2[0], qy + (1 - GAM) * dt * k1[1] + gd * f2[1], gd)
        div = max(div, float(np.abs(np.fft.ifft2(S["Dx"] * S["Tx"] * qx + S["Dy"] * S["Ty"] * qy).real).max()))
    ex = _fields(n, T_END, terms, False, "q")
    ux, uy = np.fft.ifft2(qx).real, np.fft.ifft2(qy).real
    return {"group": "P", "sol": sol, "n": n, "steps": steps,
            "error": float(max(np.abs(ux - ex[0]).max(), np.abs(uy - ex[1]).max())), "div_max": div,
            "seconds": time.time() - t0, "field": (ux, uy)}


def run_W(n, steps, sol="M1", ops=sbp63.ops, border_all=False):
    import cupy as cp
    terms = SOLUTIONS[sol]
    WS.ops = ops
    dt = T_END / steps
    gd = GAM * dt
    t0 = time.time()
    inv, C = WS.build(n, gd, border_all)
    m = 2 * n - 1
    Ai = cp.asarray(np.stack([a[:m, :m] for a in inv]))          # (n modes, m, m): the (u, v) block of the inverse
    Cg = cp.asarray(np.stack(C))                                   # (n, n, m)
    del inv
    qu, qv = _fields(n, 0.0, terms, True, "q")
    Q = cp.asarray(np.concatenate([np.fft.fft(qu, axis=0), np.fft.fft(qv, axis=0)], axis=1))   # (n modes, m)

    def Fq(t):
        fu, fv = _fields(n, t, terms, True, "f")
        return cp.asarray(np.concatenate([np.fft.fft(fu, axis=0), np.fft.fft(fv, axis=0)], axis=1))
    solve = lambda R: cp.matmul(Ai, R[:, :, None])[:, :, 0]       # noqa: E731
    div = 0.0
    for s in range(steps):
        t = s * dt
        U1 = solve(Q + gd * Fq(t + gd))
        k1 = (U1 - Q) / gd
        Q = solve(Q + (1 - GAM) * dt * k1 + gd * Fq(t + dt))
        d = cp.fft.ifft(cp.matmul(Cg, Q[:, :, None])[:, :, 0], axis=0).real
        div = max(div, float(cp.abs(d).max()))
    Qh = cp.asnumpy(Q)
    uu, vv = np.fft.ifft(Qh[:, :n], axis=0).real, np.fft.ifft(Qh[:, n:], axis=0).real
    ex = _fields(n, T_END, terms, True, "q")
    eu, ev = np.abs(uu - ex[0]), np.abs(vv - ex[1])
    return {"group": "W", "sol": sol, "n": n, "steps": steps, "error": float(max(eu.max(), ev.max())),
            "error_near_walls": float(max(np.concatenate([eu[:, :2], eu[:, -2:]], 1).max(),
                                          np.concatenate([ev[:, :2], ev[:, -2:]], 1).max())),
            "div_max": div, "seconds": time.time() - t0, "field": (uu, vv)}


def border_check(n, group, border_all=False):
    """E's important 1 on #469 (c): the border's type checked directly -- per x mode, one solve of the built stage
    system with a random right side: the multiplier lambda and |C x| (line 1e-12 each). P has no border (FFT, phi's
    mean mode skipped): only W."""
    WS.ops = sbp63.ops
    inv, C = WS.build(n, 0.01, border_all)
    m = 2 * n - 1
    rng = np.random.default_rng(0)
    lam, res = 0.0, 0.0
    for kx in range(n):
        x = inv[kx] @ np.concatenate([rng.standard_normal(m), np.zeros(n + 1)])
        lam = max(lam, abs(x[-1]))
        res = max(res, float(np.abs(C[kx] @ x[:m]).max()))
    return {"n": n, "lambda_max": lam, "Cx_max": res, "ok": bool(lam <= 1e-12 and res <= 1e-12)}


def tool_check():
    """The GPU version against walls_sbp.run (CPU) with the 6/3 operators, M1: N = 16, 32, 64, 8 steps (note 163 4's row;
    N = 64 by E's minor 1)."""
    WS.ops = sbp63.ops
    out = {}
    for n in (16, 32, 64):
        g, c = run_W(n, 8), WS.run(n, 8)
        rel = max(float(np.abs(g["field"][q] - c["field"][q]).max() / np.abs(c["field"][q]).max()) for q in (0, 1))
        out["n%d" % n] = {"rel_difference": rel, "ok": bool(rel <= 1e-10), "err_gpu": g["error"], "err_cpu": c["error"]}
    return out


def calibrate(steps=16):
    """C's important 1 on #469: the divergence of the CORRECT build on short runs (M1, T/16384's dt is not needed: the
    divergence is a per-step constraint residual) at N = 32..256 (W on the GPU, P on the CPU), and the ERROR's type
    (the border on every mode, #464) at N = 32 -- before the lines are fixed."""
    out = {"W": {}, "P": {}, "error_type_W_n32": None}
    for n in (32, 64, 128, 256):
        out["W"][n] = run_W(n, steps)["div_max"]
        out["P"][n] = run_P(n, steps)["div_max"]
    out["error_type_W_n32"] = run_W(32, steps, border_all=True)["div_max"]
    out["border_check"] = {n: border_check(n, "W") for n in (32, 64)}
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "calibrate":
    with open(sys.argv[2], "w") as fh:
        json.dump(calibrate(), fh, default=str)
    print("stage=done", flush=True)
elif __name__ == "__main__":
    print(json.dumps(tool_check()))
