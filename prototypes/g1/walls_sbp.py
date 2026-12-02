"""#268 (G1; F, 12-02 07:07: ONE wall-case diagnosis with the literature's SBP pair, no self-made closure): as walls.py
(#464) with the y direction replaced by the 4/2 staggered diagonal-norm SBP pair (prototypes/g1/sbp42.py: Shashkin et
al. 2025 appendix A, C's table on #268). A DIAGNOSIS (docs/operations.md 2.2). Fixed and pushed before the runs.

Grid / unknowns  x periodic (FFT), candidate (a) along x unchanged (u = T_x q, T_x = A^{-1}, D0_x, Pade viscosity).
        y in [0, 1], slip walls: the SBP placement -- u, phi at the centres y_c (point values in y), v at the vertices
        y_v (point values; v_0 = v_N = 0 on the walls, the N - 1 interior vertices are unknowns). In x every quantity
        is the cell / dual-cell average as in walls.py (the representation along x is that of candidate (a)).
Operators  divergence: D0_x T_x q_u + D_vc q_v (interior columns).  Gradient: x as walls.py (-(D0_x T_x)^H);
        y: G_v = -H_v^{-1} D_vc^T H_c on the interior vertices (= D_cv's interior rows by the SBP relation): the
        adjoint in the norms M_u = I x H_c, M_v = I x H_v, M_phi = I x H_c. Viscosity: as walls.py (Pade, mirrors;
        for this solution it equals the periodic doubling).
Solution  as walls.py (u = sin kx cos ky e^{-t}, v = -cos kx sin ky e^{-t}, p = 0.5 sin kx sin ky e^{-t}; v = 0 and
        du/dy = 0 on the walls, dp/dy != 0 there), point values in y.
Runs (8, as #464): space N = 16, 32, 64 at dt = T/2048; premise N = 64 at T/4096; time N = 32 at T/16, 32, 64, 128.
        Estimate (one line): #464 had the premise change 3.8e-8 of the error; the time error does not depend on the
        y-closure much, so the premise is expected well inside 1 %.
Words (the same as #464)  space: premise <= 1 %, then the slope 32 -> 64 >= 3.8 -> "空間 4 次（壁つき）", otherwise
        "空間 4 次ではない（壁つき）" (value written), premise not met -> "確かめられない（時間の誤差）". time: two ratios
        in [3.3, 4.7] -> "時間 2 次". divergence: max |D q| <= 1e-12 -> "離散の発散ゼロ（丸め）".
        Recorded (not words): the H-weighted l2 error and its slopes, the error near the walls / inside.
Prediction (A's, from the SBP theory, one line): diagonal-norm 4/2 -> interior 4, boundary 2, global s + 1 = 3 (the l2,
        for hyperbolic first-order systems); so the max-norm word "空間 4 次ではない（壁つき）" with the max slope near 2-3
        and the l2 slope near 3 (weak: the theory's s + 1 is for l2 and first-order systems, not this Stokes stage);
        時間 2 次; 離散の発散ゼロ.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes.g1.periodic import GAM, K, NU, T_END, _avg_cos, _avg_sin
from prototypes.g1.sbp42 import ops


def _grids(n):
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    yc = ((np.arange(n) + 0.5) * h)[None, :]
    yv = (np.arange(1, n) * h)[None, :]
    return h, i, yc, yv


def exact(n, t):
    h, i, yc, yv = _grids(n)
    e = math.exp(-t)
    qu = _avg_sin(i - h / 2, i + h / 2) * np.cos(K * yc) * e
    qv = -_avg_cos(i, i + h) * np.sin(K * yv) * e
    return qu, qv


def forcing(n, t):
    h, i, yc, yv = _grids(n)
    e = math.exp(-t)
    qu, qv = exact(n, t)
    c = -1.0 + NU * 2 * K * K
    pu = 0.5 * K * e * _avg_cos(i - h / 2, i + h / 2) * np.sin(K * yc)
    pv = 0.5 * K * e * _avg_sin(i, i + h) * np.cos(K * yv)
    return c * qu + pu, c * qv + pv


def y_ops(n):
    h = 1.0 / n
    Dcv, Dvc, Hv, Hc, l, r = ops(n)
    Dy = Dvc[:, 1:n]                                     # divergence on the interior vertices (v_0 = v_N = 0)
    Gy = -np.linalg.solve(Hv, Dvc.T @ Hc)[1:n, :]         # the adjoint gradient on the interior vertices
    m = n - 1

    def pade(d2):
        I = np.eye(d2.shape[0])
        return np.linalg.solve(I + d2 / 12.0, d2 / h ** 2)
    d2u = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    d2u[0, 0] += 1.0
    d2u[-1, -1] += 1.0
    d2v = -2 * np.eye(m) + np.eye(m, k=1) + np.eye(m, k=-1)
    return Dy, Gy, pade(d2u), pade(d2v), np.diag(Hc).copy(), np.diag(Hv)[1:n].copy(), float(np.abs(Gy - Dcv[1:n]).max())


def build(n, b, border_all=False):
    h = 1.0 / n
    th = 2 * np.pi * np.fft.fftfreq(n)
    d2x = -4 * np.sin(th / 2) ** 2
    Tx = 1.0 / (1.0 + d2x / 24.0)
    Lx = (d2x / h ** 2) / (1.0 + d2x / 12.0)
    Dx = (np.exp(1j * th) - 1.0) / h
    Dy, Gy, Luy, Lvy, _, _, _ = y_ops(n)
    m = n - 1
    out, divop = [], []
    for kx in range(n):
        Au = (1 - b * NU * Lx[kx]) * np.eye(n) - b * NU * Luy
        Av = (1 - b * NU * Lx[kx]) * np.eye(m) - b * NU * Lvy
        Cu = Dx[kx] * Tx[kx] * np.eye(n)
        C = np.hstack([Cu, Dy])
        Gm = np.vstack([-np.conj(Cu).T, Gy])              # x: -(D0 T)^H (H_c commutes); y: the SBP adjoint
        A = np.zeros((3 * n, 3 * n), complex)
        A[:n, :n] = Au
        A[n:2 * n - 1, n:2 * n - 1] = Av
        A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * Gm
        A[2 * n - 1:3 * n - 1, :2 * n - 1] = C
        if kx == 0 or border_all:                         # the border (sum phi = 0, a multiplier) only where the
            A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0       # gradient has a null space (A's error in the first run:
            A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0       # on every mode it forced lambda != 0 for kx != 0, i.e. a
        else:                                             # shifted constraint -- div 6.7e-4; record kept as
            A[3 * n - 1, 3 * n - 1] = 1.0                 # docs/figures/g1_walls_sbp_first.json)
        out.append(np.linalg.inv(A))
        divop.append(C)
    return out, divop


def run(n, steps, border_all=False):
    dt = T_END / steps
    gd = GAM * dt
    inv, C = build(n, gd, border_all)   # border_all=True: the ERROR's type (#464), for the detection check only
    qu, qv = exact(n, 0.0)
    Qu, Qv = np.fft.fft(qu, axis=0), np.fft.fft(qv, axis=0)
    div = 0.0

    def solve(ru, rv):
        Uo, Vo = np.zeros_like(ru), np.zeros_like(rv)
        for kx in range(n):
            sol = inv[kx] @ np.concatenate([ru[kx], rv[kx], np.zeros(n + 1)])
            Uo[kx], Vo[kx] = sol[:n], sol[n:2 * n - 1]
        return Uo, Vo

    F = lambda t: tuple(np.fft.fft(a, axis=0) for a in forcing(n, t))  # noqa: E731
    for s in range(steps):
        t = s * dt
        f1 = F(t + gd)
        U1 = solve(Qu + gd * f1[0], Qv + gd * f1[1])
        k1 = [(U1[0] - Qu) / gd, (U1[1] - Qv) / gd]
        f2 = F(t + dt)
        Qu, Qv = solve(Qu + (1 - GAM) * dt * k1[0] + gd * f2[0], Qv + (1 - GAM) * dt * k1[1] + gd * f2[1])
        d = np.array([C[kx] @ np.concatenate([Qu[kx], Qv[kx]]) for kx in range(n)])
        div = max(div, float(np.abs(np.fft.ifft(d, axis=0).real).max()))
    ex = exact(n, T_END)
    uu, vv = np.fft.ifft(Qu, axis=0).real, np.fft.ifft(Qv, axis=0).real
    eu, ev = np.abs(uu - ex[0]), np.abs(vv - ex[1])
    _, _, _, _, hc, hv, _ = y_ops(n)
    h = 1.0 / n
    l2 = math.sqrt(h * float((eu ** 2 @ hc).sum() + (ev ** 2 @ hv).sum()))
    near_u = np.concatenate([eu[:, :2], eu[:, -2:]], 1)
    near_v = np.concatenate([ev[:, :2], ev[:, -2:]], 1)
    return {"n": n, "steps": steps, "error": float(max(eu.max(), ev.max())), "error_l2H": l2,
            "error_near_walls": float(max(near_u.max(), near_v.max())),
            "error_interior": float(max(eu[:, 2:-2].max(), ev[:, 2:-2].max())),
            "div_max": div, "field": (uu, vv)}


def main(out):
    gcheck = y_ops(16)[-1]                                # |G_y - D_cv's interior rows| (the SBP relation)
    space = [run(n, 2048) for n in (16, 32, 64)]
    prem = run(64, 4096)
    pr = abs(space[2]["error"] - prem["error"]) / prem["error"]
    e = [r["error"] for r in space]
    sl = [math.log2(e[k] / e[k + 1]) for k in range(2)]
    l2 = [r["error_l2H"] for r in space]
    w_space = "確かめられない（時間の誤差）" if pr > 0.01 else ("空間 4 次（壁つき）" if sl[-1] >= 3.8 else "空間 4 次ではない（壁つき）")
    time = [run(32, s_) for s_ in (16, 32, 64, 128)]
    d = [float(max(np.abs(time[k]["field"][c] - time[k + 1]["field"][c]).max() for c in (0, 1))) for k in range(3)]
    rt = [d[0] / d[1], d[1] / d[2]]
    w_time = "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"
    dv = max(r["div_max"] for r in space + time + [prem])
    w_div = "離散の発散ゼロ（丸め）" if dv <= 1e-12 else "離散の発散 %.2e" % dv
    res = {"diagnosis": True, "candidate": "(a) along x, the 4/2 SBP pair along y, slip walls", "G_minus_Dcv": gcheck,
           "space_errors": e, "space_slopes": sl, "l2H_errors": l2,
           "l2H_slopes": [math.log2(l2[k] / l2[k + 1]) for k in range(2)],
           "near_walls": [r["error_near_walls"] for r in space], "interior": [r["error_interior"] for r in space],
           "premise_rel_change": pr, "space_word": w_space, "time_differences": d, "time_ratios": rt,
           "time_word": w_time, "div_max": dv, "div_word": w_div}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("time_differences",)}, ensure_ascii=False), flush=True)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
