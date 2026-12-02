"""#268 (G1; F: the wall case as a NEW diagnosis): candidate (a), the adjoint form, with slip walls on y (x periodic).
A DIAGNOSIS (docs/operations.md 2.2's budget). Fixed before the runs; the same solution and words as periodic.py.

Grid    x periodic (FFT); y in [0, 1] with slip walls: u (x faces, cell-centred in y), v (y faces j = 0..N; the wall faces
        j = 0, N are 0 and not unknowns), phi (cells).
Closures (A's choices, the design leaves the wall closure open: design/319 H.5)
  T     u: A^{-1} along x (periodic, as periodic.py). v: (I + L_g / 24)^{-1} along y on the interior faces, L_g the
        "graph" second difference whose end rows are one-sided (q_2 - q_1 at j = 1): design/319 H.3's symmetric closure,
        the one that keeps the row and column sums and puts the h/24 defect into the end rows' first moments. THIS is the
        closure whose end defect the diagnosis looks at.
  D0    MAC's divergence of the face values T q (v_0 = v_N = 0).  G = -(D0 T)^T (the adjoint, M = I).
  Viscosity  Pade along x (periodic); along y by the mirror images (u even, v odd about the walls), which for this
        solution equal the periodic doubling (no error added by the viscous closure: the diagnosis isolates T).
Solution  u = sin kx cos ky e^{-t}, v = -cos kx sin ky e^{-t} (v = 0 and du/dy = 0 on the walls), p = 0.5 sin kx sin ky
        e^{-t} (dp/dy != 0 on the walls), k = 2 pi, nu = 0.05, T_end = 0.5, forcing as periodic.py.
Runs (8 <= 10): space N = 16, 32, 64 at dt = T/2048; premise N = 64 at T/4096 (estimate, one line: from periodic.py's
        N = 128 numbers the change T/2048 -> T/4096 at N = 64 is ~0.4 % of its error, under the 1 % line); time N = 32 at
        dt = T/16, 32, 64, 128.
Words   space: premise |e(64, T/2048) - e(64, T/4096)| <= 1 % of e(64, T/4096), then the slope 32 -> 64 >= 3.8 ->
        "空間 4 次（壁つき）", otherwise "空間 4 次ではない（壁つき）" (the value written), premise not met -> "確かめられない
        （時間の誤差）". Recorded: the error near the walls (the two rows next to each wall) and in the interior separately.
        time: two ratios of the halving sequence in [3.3, 4.7] -> "時間 2 次"; otherwise "時間 2 次ではない".
        divergence: max |D0 T q| <= 1e-12 -> "離散の発散ゼロ（丸め）".
Prediction (A's, weak): 時間 2 次; 離散の発散ゼロ; space: no prediction (H.3 / note 160: the end rows are first order in
        their moments; whether the solution's error shows it is the question).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes.g1.periodic import GAM, K, NU, T_END, _avg_cos, _avg_sin


def exact(n, t):
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    jc = np.arange(n)[None, :] * h                         # u: cells in y
    jf = np.arange(1, n)[None, :] * h                      # v: interior faces in y
    e = math.exp(-t)
    qu = _avg_sin(i - h / 2, i + h / 2) * _avg_cos(jc, jc + h) * e
    qv = -_avg_cos(i, i + h) * _avg_sin(jf - h / 2, jf + h / 2) * e
    return qu, qv


def forcing(n, t):
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    jc = np.arange(n)[None, :] * h
    jf = np.arange(1, n)[None, :] * h
    e = math.exp(-t)
    qu, qv = exact(n, t)
    c = -1.0 + NU * 2 * K * K
    pu = 0.5 * K * e * _avg_cos(i - h / 2, i + h / 2) * _avg_sin(jc, jc + h)
    pv = 0.5 * K * e * _avg_sin(i, i + h) * _avg_cos(jf - h / 2, jf + h / 2)
    return c * qu + pu, c * qv + pv


def y_ops(n):
    h = 1.0 / n
    m = n - 1                                             # interior v faces
    Lg = np.zeros((m, m))
    for a in range(m):
        if a > 0:
            Lg[a, a - 1] += 1.0
            Lg[a, a] -= 1.0
        if a < m - 1:
            Lg[a, a + 1] += 1.0
            Lg[a, a] -= 1.0
    Ty = np.linalg.inv(np.eye(m) + Lg / 24.0)
    Dy = np.zeros((n, m))                                 # cell j: (v_{j+1} - v_j) / h, v_0 = v_N = 0; interior a = j - 1
    for j in range(n):
        if j + 1 <= n - 1:
            Dy[j, j] += 1.0 / h                           # face j + 1 -> index j
        if j >= 1:
            Dy[j, j - 1] -= 1.0 / h                       # face j -> index j - 1
    # viscosity along y: u even (mirror), v odd (Dirichlet 0 at the walls), Pade (I + d2/12) L = d2 / h^2
    def pade(d2):
        I = np.eye(d2.shape[0])
        return np.linalg.solve(I + d2 / 12.0, d2 / h ** 2)
    d2u = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    d2u[0, 0] += 1.0
    d2u[-1, -1] += 1.0                                    # mirror ghost u_{-1} = u_0
    d2v = -2 * np.eye(m) + np.eye(m, k=1) + np.eye(m, k=-1)
    return Ty, Dy, pade(d2u), pade(d2v)


def build(n, b):
    """Per x-mode: the stage matrix [[I - b nu L, b G], [D0 T, 0]] (unknowns u (n), v (n - 1), phi (n)), inverted once;
    the mode kx = 0 fixes the mean of phi (a bordered row)."""
    h = 1.0 / n
    th = 2 * np.pi * np.fft.fftfreq(n)
    d2x = -4 * np.sin(th / 2) ** 2
    Tx = 1.0 / (1.0 + d2x / 24.0)
    Lx = (d2x / h ** 2) / (1.0 + d2x / 12.0)
    Dx = (np.exp(1j * th) - 1.0) / h
    Ty, Dy, Luy, Lvy = y_ops(n)
    m = n - 1
    out, divop = [], []
    for kx in range(n):
        Au = (1 - b * NU * Lx[kx]) * np.eye(n) - b * NU * Luy
        Av = (1 - b * NU * Lx[kx]) * np.eye(m) - b * NU * Lvy
        Cu = Dx[kx] * Tx[kx] * np.eye(n)                  # D0 T on u (cells x cells)
        Cv = Dy @ Ty                                      # D0 T on v
        C = np.hstack([Cu, Cv])                           # (n, 2n - 1)
        Gm = -C.conj().T                                  # the adjoint gradient
        A = np.zeros((3 * n - 1 + 1, 3 * n - 1 + 1), complex)
        A[:n, :n] = Au
        A[n:2 * n - 1, n:2 * n - 1] = Av
        A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * Gm
        A[2 * n - 1:3 * n - 1, :2 * n - 1] = C
        if kx == 0:                                       # border: sum phi = 0 (a multiplier) ONLY at kx = 0 (A's
            A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0       # error in #464's run: on every mode it forced lambda != 0
            A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0       # for kx != 0 -- #464's record is invalid, see #268)
        else:
            A[3 * n - 1, 3 * n - 1] = 1.0
        out.append(np.linalg.inv(A))
        divop.append(C)
    return out, divop


def run(n, steps):
    dt = T_END / steps
    gd = GAM * dt
    inv, C = build(n, gd)
    m = n - 1
    qu, qv = exact(n, 0.0)
    Qu, Qv = np.fft.fft(qu, axis=0), np.fft.fft(qv, axis=0)
    div = 0.0

    def solve(ru, rv):
        Uo, Vo = np.zeros_like(ru), np.zeros_like(rv)
        for kx in range(n):
            rhs = np.concatenate([ru[kx], rv[kx], np.zeros(n + 1)])
            sol = inv[kx] @ rhs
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
    near_u = np.concatenate([eu[:, :2], eu[:, -2:]], 1)
    near_v = np.concatenate([ev[:, :2], ev[:, -2:]], 1)
    return {"n": n, "steps": steps, "error": float(max(eu.max(), ev.max())),
            "error_near_walls": float(max(near_u.max(), near_v.max())),
            "error_interior": float(max(eu[:, 2:-2].max() if n > 4 else 0, ev[:, 2:-2].max() if n > 4 else 0)),
            "div_max": div, "field": (uu, vv)}


def main(out):
    space = [run(n, 2048) for n in (16, 32, 64)]
    prem = run(64, 4096)
    pr = abs(space[2]["error"] - prem["error"]) / prem["error"]
    e = [r["error"] for r in space]
    sl = [math.log2(e[k] / e[k + 1]) for k in range(2)]
    w_space = "確かめられない（時間の誤差）" if pr > 0.01 else ("空間 4 次（壁つき）" if sl[-1] >= 3.8 else "空間 4 次ではない（壁つき）")
    time = [run(32, s_) for s_ in (16, 32, 64, 128)]
    d = [float(max(np.abs(time[k]["field"][c] - time[k + 1]["field"][c]).max() for c in (0, 1))) for k in range(3)]
    rt = [d[0] / d[1], d[1] / d[2]]
    w_time = "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"
    dv = max(r["div_max"] for r in space + time + [prem])
    w_div = "離散の発散ゼロ（丸め）" if dv <= 1e-12 else "離散の発散 %.2e" % dv
    res = {"diagnosis": True, "candidate": "(a) adjoint, slip walls on y", "space_errors": e, "space_slopes": sl,
           "near_walls": [r["error_near_walls"] for r in space], "interior": [r["error_interior"] for r in space],
           "premise_rel_change": pr, "space_word": w_space, "time_differences": d, "time_ratios": rt,
           "time_word": w_time, "div_max": dv, "div_word": w_div}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("space_slopes", "space_word", "near_walls", "interior", "premise_rel_change",
                                          "time_ratios", "time_word", "div_max", "div_word")}, ensure_ascii=False), flush=True)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
