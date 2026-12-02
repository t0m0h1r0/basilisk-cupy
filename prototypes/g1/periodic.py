"""#268 (G1, the user's decision 21; F): the single-phase fixed-MAC prototype with CCD-type high-order operators, candidate
(a) -- the adjoint form (design/319 H.2-H.3, note 160's (b)): a DIAGNOSIS (docs/operations.md 2.2's budget; not a pass /
fail, not cited as grounds for adoption). Two-dimensional, periodic (the walls come later). Fixed before the runs.

State   q: the averages of the face-normal velocity over MAC's dual control volumes (x: [x_i - h/2, x_i + h/2] x
        [y_j, y_j + h], x_i = i h; y likewise).
Faces   u = T q, T = A^{-1}, A = I + delta^2 / 24 along the component's own direction (volume average -> face-area
        average; compact, 4th order).
Constraint  D0 T q = 0 (D0: MAC's divergence of the face-area averages = the exact cell average of div u).
Gradient    the adjoint: G = -(D0 T)^T = T G0 (T symmetric on the periodic grid; G0 = MAC's gradient); M = I.
Viscosity   nu L q, L = sum over directions of (delta^2 / h^2) / (1 + delta^2 / 12) (Pade, 4th order on averages).
Time        SDIRK2 (gamma = 1 - 1/sqrt 2), every stage coupled: (I - gamma dt nu L) q' + gamma dt G phi = r, D0 T q' = 0;
            the forcing at the stage times as exact dual-volume averages. Solved exactly mode by mode (FFT: every
            operator is diagonal on the periodic grid).
Solution    the unsteady Stokes flow with forcing: u = (sin kx cos ky, -cos kx sin ky) e^{-t}, p = 0.5 sin kx sin ky e^{-t}
            (k = 2 pi, nu = 0.05; the pressure gradient is not absorbed: f = u_t - nu Lap u + grad p), T_end = 0.5.
Runs (7 <= 10): space N = 16, 32, 64, 128 at dt = T/2048 (the time error below the spatial one is CHECKED by the
        premise below); time N = 64 at dt = T/16, T/32, T/64 (+ T/2048 from the space set).
Words (light, fixed here)
  space: the max error over both components against the exact dual-volume averages at T; slope 64 -> 128 >= 3.8 ->
         "空間 4 次"; otherwise "空間 4 次ではない" (the value written). Premise: at N = 128 the error changes by <= 1 %
         when dt is halved (one more run, dt = T/4096) -- else "確かめられない（時間の誤差）".
  time:  ratios of successive field differences at N = 64 (dt = T/16, 32, 64, 2048 -> the first two ratios use
         T/16 / T/32 / T/64): both in [3.3, 4.7] -> "時間 2 次"; otherwise "時間 2 次ではない".
  divergence: max |D0 T q| over all steps and runs <= 1e-12 -> "離散の発散ゼロ（丸め）"; otherwise the value.
Prediction (A's, weak): 空間 4 次, 時間 2 次, 離散の発散ゼロ.

SECOND RUN (fixed after the first run, before the second; the first's record kept: docs/figures/g1_periodic_first.json).
A's design errors in the first: (1) its second time ratio divided by |u(T/64) - u(T/2048)| -- not a halving sequence
(for e = c dt^2 that ratio is 3, so "時間 2 次ではない" came from the construction); (2) its space premise (6.6 %) failed
at dt = T/2048. Second run (2 more runs, 10 in all): time N = 64 at dt = T/16, 32, 64, 128 (two ratios of a halving
sequence, both in [3.3, 4.7] -> "時間 2 次"); space at N = 128 with dt = T/8192: premise |e(T/4096) - e(T/8192)| <= 1 %
of e(T/8192), then the slope 64 -> 128 uses e(128) at T/8192 (N = 16, 32, 64 stay at T/2048, their premise recorded
only). The same words and lines otherwise.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

K, NU, T_END = 2 * math.pi, 0.05, 0.5
GAM = 1.0 - 1.0 / math.sqrt(2.0)


def _avg_sin(a, b):
    return (np.cos(K * a) - np.cos(K * b)) / (K * (b - a))


def _avg_cos(a, b):
    return (np.sin(K * b) - np.sin(K * a)) / (K * (b - a))


def exact(n, t):
    """Dual-volume averages of u (x faces) and v (y faces)."""
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    j = np.arange(n)[None, :] * h
    e = math.exp(-t)
    qx = _avg_sin(i - h / 2, i + h / 2) * _avg_cos(j, j + h) * e
    qy = -_avg_cos(i, i + h) * _avg_sin(j - h / 2, j + h / 2) * e
    return qx, qy


def forcing(n, t):
    """f = u_t - nu Lap u + grad p, as dual-volume averages: u_t = -u, Lap u = -2 k^2 u, grad p = 0.5 k e^{-t} (cos kx sin ky,
    sin kx cos ky)."""
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    j = np.arange(n)[None, :] * h
    e = math.exp(-t)
    qx, qy = exact(n, t)
    c = -1.0 + NU * 2 * K * K
    px = 0.5 * K * e * _avg_cos(i - h / 2, i + h / 2) * _avg_sin(j, j + h)
    py = 0.5 * K * e * _avg_sin(i, i + h) * _avg_cos(j - h / 2, j + h / 2)
    return c * qx + px, c * qy + py


def symbols(n):
    h = 1.0 / n
    th = 2 * np.pi * np.fft.fftfreq(n)
    d2 = -4 * np.sin(th / 2) ** 2                          # delta^2
    T1 = 1.0 / (1.0 + d2 / 24.0)
    Lp1 = (d2 / h ** 2) / (1.0 + d2 / 12.0)
    D1 = (np.exp(1j * th) - 1.0) / h                     # D0: (u_{i+1} - u_i) / h (cell i between faces i, i + 1)
    G1 = (1.0 - np.exp(-1j * th)) / h                    # G0: (p_i - p_{i-1}) / h (face i)
    X = lambda a: a[:, None] + 0 * th[None, :]          # noqa: E731  along x (axis 0)
    Y = lambda a: a[None, :] + 0 * th[:, None]          # noqa: E731  along y (axis 1)
    return {"Tx": X(T1), "Ty": Y(T1), "Dx": X(D1), "Dy": Y(D1), "Gx": X(G1), "Gy": Y(G1), "L": X(Lp1) + Y(Lp1)}


def stage(S, rx, ry, b):
    """(I - b nu L) q + b G phi = r, D0 T q = 0, G = T G0. Returns qx, qy (Fourier)."""
    a = 1.0 - b * NU * S["L"]
    gx, gy = S["Tx"] * S["Gx"], S["Ty"] * S["Gy"]
    cx, cy = S["Dx"] * S["Tx"], S["Dy"] * S["Ty"]
    den = b * (cx * gx + cy * gy) / a
    num = (cx * rx + cy * ry) / a
    phi = np.where(np.abs(den) > 1e-300, num / np.where(np.abs(den) > 1e-300, den, 1.0), 0.0)
    return (rx - b * gx * phi) / a, (ry - b * gy * phi) / a


def run(n, steps):
    S = symbols(n)
    dt = T_END / steps
    qx, qy = (np.fft.fft2(a) for a in exact(n, 0.0))
    div = 0.0
    F = lambda t: tuple(np.fft.fft2(a) for a in forcing(n, t))  # noqa: E731
    for s in range(steps):
        t = s * dt
        gd = GAM * dt
        f1 = F(t + gd)
        U1 = stage(S, qx + gd * f1[0], qy + gd * f1[1], gd)
        k1 = [(U1[c] - (qx, qy)[c]) / gd for c in (0, 1)]       # includes the stage's own forcing / pressure / viscosity
        f2 = F(t + dt)
        U2 = stage(S, qx + (1 - GAM) * dt * k1[0] + gd * f2[0], qy + (1 - GAM) * dt * k1[1] + gd * f2[1], gd)
        qx, qy = U2
        d = np.fft.ifft2(S["Dx"] * S["Tx"] * qx + S["Dy"] * S["Ty"] * qy).real
        div = max(div, float(np.abs(d).max()))
    ex = exact(n, T_END)
    ux, uy = np.fft.ifft2(qx).real, np.fft.ifft2(qy).real
    return {"n": n, "steps": steps, "error": float(max(np.abs(ux - ex[0]).max(), np.abs(uy - ex[1]).max())),
            "div_max": div, "field": (ux, uy)}


def main(out, mode="first"):
    if mode == "second":
        return main2(out)
    if mode == "third":
        return main3(out)
    space = [run(n, 2048) for n in (16, 32, 64, 128)]
    prem = run(128, 4096)
    time = [run(64, s) for s in (16, 32, 64)] + [space[2]]
    e = [r["error"] for r in space]
    sl = [math.log2(e[k] / e[k + 1]) for k in range(3)]
    pr = abs(prem["error"] - e[3]) / e[3]
    w_space = "確かめられない（時間の誤差）" if pr > 0.01 else ("空間 4 次" if sl[-1] >= 3.8 else "空間 4 次ではない")
    d = [float(max(np.abs(time[k]["field"][c] - time[k + 1]["field"][c]).max() for c in (0, 1))) for k in range(3)]
    rt = [d[0] / d[1], d[1] / d[2]]
    w_time = "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"
    dv = max(r["div_max"] for r in space + time + [prem])
    w_div = "離散の発散ゼロ（丸め）" if dv <= 1e-12 else "離散の発散 %.2e" % dv
    res = {"diagnosis": True, "candidate": "(a) adjoint", "space_errors": e, "space_slopes": sl, "premise_rel_change": pr,
           "space_word": w_space, "time_differences": d, "time_ratios": rt, "time_errors": [r["error"] for r in time],
           "time_word": w_time, "div_max": dv, "div_word": w_div}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("space_slopes", "space_word", "time_ratios", "time_word", "div_max", "div_word",
                                          "premise_rel_change")}, ensure_ascii=False), flush=True)
    print("stage=done", flush=True)


def main3(out):
    """THIRD RUN (F on #268: one run added for the space premise; dt chosen by an estimate BEFORE the run).
    Estimate (from the second run): e(128, T/4096) = 1.484e-8, e(128, T/8192) = 1.507e-8; with a time error c dt^2 the
    change T/8192 -> T/16384 is a quarter of 2.3e-10, i.e. ~5.8e-11 = ~0.4 % of the error: T/16384 is expected to meet
    the 1 % premise. Premise: |e(T/8192) - e(T/16384)| <= 1 % of e(T/16384); the slope 64 -> 128 uses e(128, T/16384)
    against e(64, T/2048) (from the second run's record). Words as before."""
    with open("docs/figures/g1_periodic_second.json") as fh:
        prev = json.load(fh)
    r = run(128, 16384)
    e8192 = prev["space_errors"][3]
    pr = abs(e8192 - r["error"]) / r["error"]
    e = prev["space_errors"][:3] + [r["error"]]
    sl = [math.log2(e[k] / e[k + 1]) for k in range(3)]
    w = "確かめられない（時間の誤差）" if pr > 0.01 else ("空間 4 次" if sl[-1] >= 3.8 else "空間 4 次ではない")
    res = {"diagnosis": True, "mode": "third", "e128_T16384": r["error"], "e128_T8192": e8192, "premise_rel_change": pr,
           "space_errors": e, "space_slopes": sl, "space_word": w, "div_max": r["div_max"]}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    print("stage=done", flush=True)


def main2(out):
    space = [run(n, 2048) for n in (16, 32, 64)]
    r4096, r8192 = run(128, 4096), run(128, 8192)
    pr = abs(r4096["error"] - r8192["error"]) / r8192["error"]
    e = [r["error"] for r in space] + [r8192["error"]]
    sl = [math.log2(e[k] / e[k + 1]) for k in range(3)]
    w_space = "確かめられない（時間の誤差）" if pr > 0.01 else ("空間 4 次" if sl[-1] >= 3.8 else "空間 4 次ではない")
    time = [run(64, s_) for s_ in (16, 32, 64, 128)]
    d = [float(max(np.abs(time[k]["field"][c] - time[k + 1]["field"][c]).max() for c in (0, 1))) for k in range(3)]
    rt = [d[0] / d[1], d[1] / d[2]]
    w_time = "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"
    dv = max(r["div_max"] for r in space + time + [r4096, r8192])
    w_div = "離散の発散ゼロ（丸め）" if dv <= 1e-12 else "離散の発散 %.2e" % dv
    res = {"diagnosis": True, "candidate": "(a) adjoint", "mode": "second", "space_errors": e, "space_slopes": sl,
           "premise_rel_change": pr, "e128_T4096": r4096["error"], "space_word": w_space, "time_differences": d,
           "time_ratios": rt, "time_errors": [r["error"] for r in time], "time_word": w_time, "div_max": dv,
           "div_word": w_div}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("space_slopes", "space_word", "time_ratios", "time_word", "div_max", "div_word",
                                          "premise_rel_change")}, ensure_ascii=False), flush=True)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
