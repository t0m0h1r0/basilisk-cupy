"""#145 B 7459396278 (順 2：PR-2): the uniform-advection run of D's #518 76.3 (head 193f9bc; the numbers of 76.6's table):
the CCD version of G1's periodic stage (prototypes/g1/ccd_periodic, the projection pair T6) with a uniform advection
U = (1, 0.5) added (the Oseen type: u_t + (U . grad) u = -grad p + nu Lap u + f).

Transport (D's lemma 112-1, 76.1): along each line, the primitive F of the volume averages q (F_{j+1/2} - F_{j-1/2} =
h q_j; the mean is taken out and added back), the face values u_{j+1/2} = (D1 F)_{j+1/2} with D1 the library's CCD first
derivative (basilisk_cupy.discretization.ccd.ccd_matrices(n, h, periodic, periodic): one coupled f' / f'' solve, its f'
rows), and the flux difference N(q)_i = U (u_{i+1/2} - u_{i-1/2}) / h. Both components (u on x faces, v on y faces) use
the same line operator. The operator is BUILT as that composition in physical space (``transport_line``); its symbol is
read off the built matrix (circulant: the FFT of the first column). Known answer (D, 76.1): the symbol is D1's symbol.
Time: SDIRK2 (G1's form, every stage coupled), the transport inside each stage implicitly: (I - b (nu L - N)) q + b G phi
= r, D0 T q = 0 (D 76.3: ``a = 1 - b nu L`` becomes ``1 - b (nu L - N)``).
Solution: G1's M1 (and M2) moved with U: q(x, t) = q_G1(x - U t, t); the forcing f(x, t) = f_G1(x - U t, t) (u_t + U . grad
u = -u). Both are trigonometric polynomials of few modes: moved by the Fourier phase exp(-i k . U t) (tool row K3: equal
to the grid-integer shift).
Gate: the projection pair through ``ccd_periodic.symbols_t6`` (opclass TABLE: "CCD から導いた作用素"); the transport's
D1 from ``ccd_matrices`` (read by the gate as "CCD"; tool row G2: the run's direct call equals the probed one). The
composition (primitive -> D1 -> flux difference) is not read by the gate mechanically: its symbol is checked against
D1's (tool row K1) and its circulant structure (K2).

Readings (D's #518 76.4 lines; 76.6's numbers; copied in PRED, D's text and A's reading apart): T-1 .. T-9.
Usage: python -m prototypes.g1.transport_uniform <outdir> <out.json>          (the run)
       python -m prototypes.g1.transport_uniform --tools                       (tool rows only)
       python -m prototypes.g1.transport_uniform --smoke                       (tool rows + one short run each)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from prototypes import opclass as OC
from prototypes.g1 import ccd_periodic as CP
from prototypes.g1 import formal as F

K, NU, T_END, GAM = F.K, F.NU, F.T_END, F.GAM
U0 = (1.0, 0.5)
LINE_DIV = 1e-12
LINE_MOM = 1e-12
DEGEN = 1e-11

# runs: (sol, tmode, n, steps)
T4_RUNS = ((32, 32768), (32, 65536))                     # T-4: the premise
T5_NS, T5_STEPS = (16, 24, 32), 65536                    # T-5 / T-6
T7_N, T7_STEPS = 64, (64, 128, 256, 512)                 # T-7
T1_NS = (16, 32, 64, 128)                                # T-1 (operator reading)
T8_NS, T8_STEPS, T8_NUS = (16, 32, 64), (8, 64, 4096), (NU, 0.0)   # T-8 (operator reading)
T2_NS = (8, 16)                                          # T-2 (dense operators: 2 n^2 unknowns)
T9_NS, T9_STEPS, T9_PREMISE = (32, 48, 64), 65536, (64, 32768)   # T-9 (D #577 7461381701; #518 76.6, head 43f5b5b)

# D's numbers (#518 76.6, head 193f9bc): the script's values to copy (D: "A の本に写すのは 76.6 節の表")
D_T1 = {16: -1.1165e-4, 32: -1.0726e-4, 64: -1.0618e-4, 128: -1.0589e-4}
D_T1_FORMULA = -1.0 / 9450.0
D_T4 = {"32_32768": 1.134843e-08, "32_65536": 1.120462e-08, "premise": 0.0128}   # str keys: the record is JSON (E 7461410037)
D_T5 = (5.996, 5.988)
D_T6 = {16: 7.1368e-07, 24: 6.2746e-08, 32: 1.1205e-08}
D_T7 = (4.006, 4.003)
D_T8 = 2.3e-14
D_T9 = {32: 5.806901e-07, 48: 5.054353e-08, 64: 9.025343e-09, "premise_e": 9.669040e-09, "premise": 0.0713,
        "slopes": (6.021, 5.989), "roundoff": 9.4e-04}
LINES = {"T-1": {"slope": (5.8, 6.2), "ratio": (0.9, 1.1)}, "T-2": 1e-12, "T-3": 1e-12, "T-4": 0.10,
         "T-5": (5.7, 6.3), "T-6": (0.8, 1.25), "T-7": (3.3, 4.7), "T-8": 1e-12, "roundoff": 1e-3,
         "T-9": {"premise": 0.10, "slope": (5.7, 6.3), "ratio": (0.8, 1.25)}}
ROUND_PER_STEP = 1.3e-16                                  # #566: the roundoff estimate per step (D 76.6 "使い方")

PRED = {
    "T-1": {"D": "76.4/76.6 T-1：輸送の記号の相対の誤差 ÷ θ⁶（作用素の読み。N = 16〜128）。式 −1/9450 = −1.058e-4、台本 −1.1165e-4・"
                 "−1.0726e-4・−1.0618e-4・−1.0589e-4。線：傾き 6 ± 0.2、値は式の 0.9〜1.1 倍。堅い",
            "A": "組んだ輸送の作用素の記号（M1 の波数 θ = 2π/N）の相対の誤差 ÷ θ⁶ が、N = 16・32・64・128 の 4 つとも式の [0.9, 1.1] 倍、"
                 "隣りの組の傾き 3 つが全て [5.8, 6.2]"},
    "T-2": {"D": "76.4 T-2：輸送と射影の交換子、輸送の作用素の対称な部分（÷ 作用素の大きさ）。丸め、≤ 1e-12。堅い。"
                 "76.6：この台本では測れない：実装の行で読む",
            "A": "N = 8・16 の密な行列（2N² 個の未知数）で ‖NP − PN‖₂ ÷ (‖N‖₂‖P‖₂) と ‖N + Nᵀ‖₂ ÷ (2‖N‖₂) が共に ≤ 1e-12"},
    "T-3": {"D": "76.4 T-3：離散の発散、運動量の総量の変化（全てのステップ）。丸め、≤ 1e-12。堅い",
            "A": "全ての本の全てのステップで max|D₀Tq| ≤ 1e-12、かつ運動量の総量 h² Σq（両成分）の初めからの変化の最大 ≤ 1e-12"},
    "T-4": {"D": "76.6 T-4：前提：N = 32 で、ステップ数 32768 と 65536 の誤差の差 ÷ 65536 の誤差。台本 1.134843e-08・1.120462e-08、"
                 "+0.0128。線 ≤ 0.10（外れたら次数を読まない）",
            "A": "(e(32, 32768) − e(32, 65536)) ÷ e(32, 65536) の絶対値 ≤ 0.10。符号つきの値も記録"},
    "T-5": {"D": "76.6 T-5：空間の次数：N = 16・24・32、ステップ数 65536 の傾き 2 つ。台本 5.996・5.988。線 両方 6 ± 0.3",
            "A": "M1・T₆・65536 ステップ、傾き log(e₁₆/e₂₄)/log(24/16) と log(e₂₄/e₃₂)/log(32/24) が共に [5.7, 6.3]。T-4 が外れなら読まない"},
    "T-6": {"D": "76.6 T-6：誤差の大きさ（65536 ステップ）7.1368e-07・6.2746e-08・1.1205e-08。線 台本の値の 0.8〜1.25 倍。"
                 "丸めの積もり（1.3e-16 × ステップ数）が N = 32 の値の 1e-3 以下である事を前提に足す",
            "A": "e(N) ÷ 台本の値が 3 つとも [0.8, 1.25]。前提：1.3e-16 × 65536 ÷ e(32, 65536) ≤ 1e-3（外れたら読まない）"},
    "T-7": {"D": "76.6 T-7：時間の次数（N = 64、Δt を半分にした逐次の差の比 2 つ）。台本 4.006・4.003。線 両方 [3.3, 4.7]。堅い",
            "A": "M1・T₆・N = 64、ステップ数 64・128・256・512 の場の差（両成分の最大）の比 2 つが共に [3.3, 4.7]"},
    "T-8": {"D": "76.6 T-8：力の無い時の 1 ステップの増幅率（18 組：N = 16・32・64 × ステップ数 8・64・4096 × ν = 0.05・0）。"
                 "max|R| − 1 = +2.3e-14。線 ≤ 1 + 1e-12。堅い（A 安定）",
            "A": "組んだ輸送の作用素の記号と、CCD の D₂ の記号から、SDIRK2 の R を全てのモードで計算し、18 組の max|R| − 1 ≤ 1e-12"},
    "T-9": {"D": "76.6 T-9：M2 の空間の次数（時間について厳密、N = 32・48・64・96）。T₄：3.927・3.965・3.982、T₆：6.020・6.016・6.004。"
                 "線 T₄：4 ± 0.2、T₆：6 ± 0.3",
            "A": "（76.4 の時間について厳密な値は読まない。下の T-9 本で読む）"},
    "T-9 本": {"D": "#577 7461381701（#518 76.6、head 43f5b5b。未監修）：M2・T₆・U = (1, 0.5)、N = 32・48・64、ステップ数 65536 の誤差 "
                    "5.806901e-07・5.054353e-08・9.025343e-09、線 台本の値の 0.8〜1.25 倍。空間の次数（傾き 2 つ）6.021・5.989、線 6 ± 0.3。"
                    "前提（時間の誤差）：N = 64 で 32768 と 65536 ステップの誤差の差 ÷ 後者 +0.0713（32768 ステップの誤差 9.669040e-09）、"
                    "線 ≤ 0.10（外れたら T-9 を読まない）。前提（丸めの積もり）：1.3e-16 × 65536 ÷ e(64) = 9.4e-04、線 ≤ 1e-3"
                    "（外れた時は「読めない」）。N = 96 は読まない",
               "A": "M2・T₆・65536 ステップ：e(N) ÷ 台本の値が 3 つとも [0.8, 1.25]、傾き log(e₃₂/e₄₈)/log(48/32) と "
                    "log(e₄₈/e₆₄)/log(64/48) が共に [5.7, 6.3]。前提 2 つ（|e(64, 32768) − e(64, 65536)| ÷ e(64, 65536) ≤ 0.10、"
                    "1.3e-16 × 65536 ÷ e(64, 65536) ≤ 1e-3）のどちらかが外れたら、両方の語を読まない"},
    "退化": {"D": "76.4：誤差が 1e-11 より小さい本は読まない。", "A": "読む本の誤差のどれかが 1e-11 未満なら、その行を読まない"},
}


# ---------------------------------------------------------------- operators
def ccd_d1(n, via_call=True):
    """The library's periodic CCD D1 (n x n, h = 1/n): one coupled f' / f'' solve, its f' rows."""
    from basilisk_cupy.discretization import ccd
    f = OC.call if via_call else (lambda g, *a: g(*a))
    return np.asarray(f(ccd.ccd_matrices, n, 1.0 / n, "periodic", "periodic")[0])


def transport_line(n, D1=None):
    """N_line (n x n, unit speed): q -> F (primitive at the faces x_{j+1/2}, mean out) -> D1 F + mean -> flux difference."""
    h = 1.0 / n
    D1 = ccd_d1(n, via_call=False) if D1 is None else D1
    I = np.eye(n)
    C = h * np.tril(np.ones((n, n))) @ (I - np.full((n, n), 1.0 / n))     # F_j = h sum_{m <= j} (q_m - mean)
    Mean = np.full((n, n), 1.0 / n)
    face = D1 @ C + Mean                                                   # u_{j+1/2}
    Dm = (I - np.roll(I, -1, axis=1)) / h                                  # (u_{i+1/2} - u_{i-1/2}) / h
    return Dm @ face


def transport_symbol(n, D1=None):
    """The symbol (numpy FFT order) of the built line operator: FFT of its first column (checked circulant by K2)."""
    return np.fft.fft(transport_line(n, D1)[:, 0])


def symbols(n, tmode="T6", U=U0, tr="ccd"):
    """G1's symbols (T6: through the gate's TABLE entry symbols_t6) with the transport symbol N added (speed U).
    tr = "cd2": the transport symbol replaced by the 2nd-order centred difference (tool row S1 only)."""
    S = OC.call(CP._t6_entry(), n) if tmode == "T6" else CP.symbols_ccd(n, tmode, via_call=False)
    nl = transport_symbol(n) if tr == "ccd" else 1j * np.sin(2 * np.pi * np.fft.fftfreq(n)) * n
    th = 2 * np.pi * np.fft.fftfreq(n)
    X = lambda a: a[:, None] + 0 * th[None, :]      # noqa: E731
    Y = lambda a: a[None, :] + 0 * th[:, None]      # noqa: E731
    S = dict(S)
    S["N"] = U[0] * X(nl) + U[1] * Y(nl)
    return S


def stage(S, rx, ry, b):
    """(I - b (nu L - N)) q + b G phi = r, D0 T q = 0 (G1's stage with the transport added)."""
    a = 1.0 - b * (NU * S["L"] - S["N"])
    gx, gy = S["Tx"] * S["Gx"], S["Ty"] * S["Gy"]
    cx, cy = S["Dx"] * S["Tx"], S["Dy"] * S["Ty"]
    den = b * (cx * gx + cy * gy) / a
    num = (cx * rx + cy * ry) / a
    nz = np.abs(den) > 1e-300
    phi = np.where(nz, num / np.where(nz, den, 1.0), 0.0)
    return (rx - b * gx * phi) / a, (ry - b * gy * phi) / a


def phase(n, t, U=U0):
    """exp(-i k . U t) on the FFT grid (k = 2 pi * integer)."""
    m = np.fft.fftfreq(n) * n
    return np.exp(-1j * 2 * np.pi * (U[0] * m[:, None] + U[1] * m[None, :]) * t)


def run(n, steps, sol="M1", tmode="T6", keep_field=True, U=U0, tr="ccd"):
    terms = F.SOLUTIONS[sol]
    S = symbols(n, tmode, U, tr)
    dt = T_END / steps
    q0 = [np.fft.fft2(a) for a in F._fields(n, 0.0, terms, False, "q")]
    f0 = [np.fft.fft2(a) for a in F._fields(n, 0.0, terms, False, "f")]     # G1's forcing at t = 0 (factor e^{-t})
    qx, qy = q0
    m0 = [float(np.fft.ifft2(c).real.sum()) / n ** 2 for c in q0]
    div = mom = 0.0
    t0 = time.time()

    def Fo(t):
        p = phase(n, t, U) * math.exp(-t)
        return f0[0] * p, f0[1] * p
    for s in range(steps):
        t = s * dt
        gd = GAM * dt
        f1 = Fo(t + gd)
        U1 = stage(S, qx + gd * f1[0], qy + gd * f1[1], gd)
        k1 = [(U1[c] - (qx, qy)[c]) / gd for c in (0, 1)]
        f2 = Fo(t + dt)
        qx, qy = stage(S, qx + (1 - GAM) * dt * k1[0] + gd * f2[0], qy + (1 - GAM) * dt * k1[1] + gd * f2[1], gd)
        ux, uy = np.fft.ifft2(qx).real, np.fft.ifft2(qy).real
        div = max(div, float(np.abs(np.fft.ifft2(S["Dx"] * S["Tx"] * qx + S["Dy"] * S["Ty"] * qy).real).max()))
        mom = max(mom, abs(float(ux.sum()) / n ** 2 - m0[0]), abs(float(uy.sum()) / n ** 2 - m0[1]))
    p = phase(n, T_END, U) * math.exp(-T_END)
    ex = [np.fft.ifft2(c * p).real for c in q0]
    ux, uy = np.fft.ifft2(qx).real, np.fft.ifft2(qy).real
    eu, ev = float(np.abs(ux - ex[0]).max()), float(np.abs(uy - ex[1]).max())
    r = {"sol": sol, "tmode": tmode, "n": n, "steps": steps, "error": max(eu, ev), "error_u": eu, "error_v": ev,
         "div_max": div, "mom_max": mom, "seconds": time.time() - t0}
    if keep_field:
        r["field"] = (ux, uy)
    return r


# ---------------------------------------------------------------- operator readings
def t1_rows():
    """T-1: relative error of the built transport symbol at the M1 wavenumber (index 1: theta = 2 pi / n) / theta^6."""
    out = {}
    for n in T1_NS:
        th = 2 * math.pi / n
        nl = transport_symbol(n)[1]
        exact = 1j * th * n                         # i k for k = 2 pi (unit speed): i theta / h
        rel = float(((nl - exact) / exact).real)
        out[n] = {"rel": rel, "over_theta6": rel / th ** 6, "imag_rel": float(((nl - exact) / exact).imag)}
    return out


def t1_word(r):
    ns = sorted(r)
    ratio = [r[n]["over_theta6"] / D_T1_FORMULA for n in ns]
    sl = [math.log(abs(r[a]["rel"]) / abs(r[b]["rel"])) / math.log(b / a) for a, b in zip(ns, ns[1:])]
    lo, hi = LINES["T-1"]["ratio"]
    slo, shi = LINES["T-1"]["slope"]
    ok = all(lo <= x <= hi for x in ratio) and all(slo <= x <= shi for x in sl)
    return {"word": "当たり" if ok else "外れ", "ratio": ratio, "slopes": sl,
            "over_theta6": [r[n]["over_theta6"] for n in ns], "D": [D_T1[n] for n in ns]}


def dense_ops(n, tmode="T6"):
    """Dense 2 n^2 operators on (qx, qy) (row-major n x n each): N (transport, U0) and P (the projection of the stage:
    q -> q - G (D0 T G)^+ D0 T q), built from the same symbols as the run."""
    S = symbols(n, tmode)
    m = 2 * n * n
    Nm, Pm = np.zeros((m, m)), np.zeros((m, m))
    gx, gy = S["Tx"] * S["Gx"], S["Ty"] * S["Gy"]
    cx, cy = S["Dx"] * S["Tx"], S["Dy"] * S["Ty"]
    den = cx * gx + cy * gy
    nz = np.abs(den) > 1e-300
    for k in range(m):
        e = np.zeros(m)
        e[k] = 1.0
        a, b = (np.fft.fft2(e[:n * n].reshape(n, n)), np.fft.fft2(e[n * n:].reshape(n, n)))
        Nm[:, k] = np.concatenate([np.fft.ifft2(S["N"] * a).real.ravel(), np.fft.ifft2(S["N"] * b).real.ravel()])
        phi = np.where(nz, (cx * a + cy * b) / np.where(nz, den, 1.0), 0.0)
        Pm[:, k] = np.concatenate([np.fft.ifft2(a - gx * phi).real.ravel(), np.fft.ifft2(b - gy * phi).real.ravel()])
    return Nm, Pm


def t2_rows():
    out = {}
    for n in T2_NS:
        Nm, Pm = dense_ops(n)
        nn, pn = np.linalg.norm(Nm, 2), np.linalg.norm(Pm, 2)
        out[n] = {"commutator": float(np.linalg.norm(Nm @ Pm - Pm @ Nm, 2) / (nn * pn)),
                  "symmetric": float(np.linalg.norm(Nm + Nm.T, 2) / (2 * nn)), "norm_N": float(nn), "norm_P": float(pn)}
    return out


def t2_word(r):
    worst = max(max(v["commutator"], v["symmetric"]) for v in r.values())
    return {"word": "当たり" if worst <= LINES["T-2"] else "外れ", "worst": worst}


def amplification(n, steps, nu):
    S = symbols(n)
    mu = nu * S["L"] - S["N"]
    dt = T_END / steps
    A = 1.0 / (1.0 - GAM * dt * mu)
    R = 1.0 + GAM * dt * mu * A + (1 - GAM) * dt * mu * A * A
    return float(np.abs(R).max()) - 1.0


def t8_rows():
    return {"%d_%d_%g" % (n, s, nu): amplification(n, s, nu) for n in T8_NS for s in T8_STEPS for nu in T8_NUS}


def t8_word(r):
    worst = max(r.values())
    return {"word": "当たり" if worst <= LINES["T-8"] else "外れ", "worst": worst, "D": D_T8}


# ---------------------------------------------------------------- tool rows
def tools(verbose=True):
    ok, info = {}, {}
    # K1: the built symbol equals the library D1's symbol (D 76.1 lemma 112-1)
    w = 0.0
    for n in (8, 16, 32, 64):
        d1 = np.fft.fft(ccd_d1(n, via_call=False)[:, 0])
        nl = transport_symbol(n)
        w = max(w, float(np.abs(nl - d1).max() / np.abs(d1).max()))
    ok["K1"] = w <= 1e-12
    info["K1"] = w
    # K2: the built line operator is circulant (translation invariant), relative to its size
    c = 0.0
    for n in (8, 16, 32):
        A = transport_line(n)
        c = max(c, float(np.abs(np.roll(np.roll(A, 1, 0), 1, 1) - A).max() / np.abs(A).max()))
    ok["K2"] = c <= 1e-12
    info["K2"] = c
    # K3: the phase-moved fields equal the grid-integer shift (N = 16, t = 0.25: shift (4h, 2h))
    n, t = 16, 0.25
    d3 = 0.0
    for part in ("q", "f"):
        base = F._fields(n, 0.0, F.SOLUTIONS["M2"], False, part)
        moved = [np.fft.ifft2(np.fft.fft2(a) * phase(n, t)).real for a in base]
        d3 = max(d3, max(float(np.abs(moved[k] - np.roll(np.roll(base[k], 4, 0), 2, 1)).max()) for k in (0, 1)))
    ok["K3"] = d3 <= 1e-13
    info["K3"] = d3
    # K4: U = 0 reproduces G1's CCD T6 run (ccd_periodic.run_P) bit for bit at a short run
    a = run(16, 64, "M2", "T6", keep_field=False, U=(0.0, 0.0))["error"]
    b = CP.run_P(16, 64, "M2", "CCD", "T6")["error"]
    ok["K4"] = abs(a - b) <= 1e-14
    info["K4"] = [a, b]
    # K5: the stage closes the known answer -- the moved exact solution for the semi-discrete exact transport is not
    # available; instead, a manufactured check: one step's residual of the stage equations at N = 8 (both equations)
    S = symbols(8)
    rng = np.random.default_rng(1)
    rx, ry = (np.fft.fft2(rng.standard_normal((8, 8))) for _ in (0, 1))
    b_ = 0.01
    qx, qy = stage(S, rx, ry, b_)
    gx, gy = S["Tx"] * S["Gx"], S["Ty"] * S["Gy"]
    cx, cy = S["Dx"] * S["Tx"], S["Dy"] * S["Ty"]
    a_ = 1.0 - b_ * (NU * S["L"] - S["N"])
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (a_ * qx - rx) / (-b_ * gx)
    con = float(np.abs(cx * qx + cy * qy).max())
    # momentum residual with phi recovered from the x equation where gx != 0, checked on the y equation
    m = np.abs(gx) > 1e-8
    phi = np.where(m, phi, 0.0)
    my = np.abs(gy) > 1e-8
    res_y = float(np.abs(np.where(m & my, a_ * qy + b_ * gy * phi - ry, 0.0)).max())
    ok["K5"] = con <= 1e-10 and res_y <= 1e-10 * float(np.abs(ry).max())
    info["K5"] = [con, res_y]
    # G1 / G2: the gate
    with OC.trace() as tr:
        OC.call(CP._t6_entry(), 16)
    rec = OC.space_record(tr)
    g1 = {"status": OC.gate_space(rec, CP.T6_CLASS)[0], "class": rec["space_operator_class"]}
    ok["G1"] = g1["status"] == "OK" and g1["class"] == CP.T6_CLASS
    with OC.trace() as tr:
        Dp = ccd_d1(16, via_call=True)
    rec2 = OC.space_record(tr)
    g2 = {"status": OC.gate_space(rec2, "CCD")[0], "class": rec2["space_operator_class"],
          "same": bool(np.array_equal(Dp, ccd_d1(16, via_call=False)))}
    ok["G2"] = g2["status"] == "OK" and g2["class"] == "CCD" and g2["same"]
    info["G1"], info["G2"] = g1, g2
    # S1 (sensitivity): the transport symbol replaced by the 2nd-order centred difference -> the T-6 error grows >= 10x
    e_cd = run(16, 2048, keep_field=False, tr="cd2")["error"]
    e_ccd = run(16, 2048, keep_field=False)["error"]
    ok["S1"] = e_cd >= 10 * e_ccd
    info["S1"] = [e_cd, e_ccd]
    if verbose:
        print("TOOLS " + " ".join("%s=%s" % (k, v) for k, v in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, default=str), flush=True)
    return ok, info


# ---------------------------------------------------------------- run and words
def runs():
    out = [("M1", "T6", n, s) for n, s in T4_RUNS]
    out += [("M1", "T6", n, T5_STEPS) for n in T5_NS if (n, T5_STEPS) not in T4_RUNS]
    out += [("M1", "T6", T7_N, s) for s in T7_STEPS]
    out += [("M2", "T6", n, T9_STEPS) for n in T9_NS] + [("M2", "T6") + T9_PREMISE]
    return out


def name(k):
    return "%s_%s_n%d_s%d" % k


def _do(a):
    outdir, k = a
    p = os.path.join(outdir, name(k))
    r = run(k[2], k[3], k[0], k[1])
    np.savez(p + ".tmp.npz", u=r["field"][0], v=r["field"][1])
    os.replace(p + ".tmp.npz", p + ".npz")
    with open(p + ".json.tmp", "w") as fh:
        json.dump({x: y for x, y in r.items() if x != "field"}, fh)
    os.replace(p + ".json.tmp", p + ".json")
    print("run=%s %.0fs" % (name(k), r["seconds"]), flush=True)
    return p


def words(outdir):
    r, bad, w = {}, set(), {}
    for k in runs():
        p = os.path.join(outdir, name(k)) + ".json"
        if os.path.exists(p):
            j = json.load(open(p))
            r[k] = j
            if j["div_max"] > LINE_DIV or j["mom_max"] > LINE_MOM:
                bad.add(k)
    miss = [name(k) for k in runs() if k not in r]
    dv = max((j["div_max"] for j in r.values()), default=None)
    mm = max((j["mom_max"] for j in r.values()), default=None)
    w["T-3"] = {"word": "確かめられない（本が欠けている）" if miss else
                ("当たり" if not bad else "外れ"), "div_max": dv, "mom_max": mm}

    def e(k):
        return r[k]["error"] if (k in r and k not in bad) else None
    a, b = (e(("M1", "T6") + k) for k in T4_RUNS)
    pr = (a - b) / b if (a and b) else None
    w["T-4"] = {"word": "確かめられない（本が欠けているか無効）" if pr is None else
                ("当たり" if abs(pr) <= LINES["T-4"] else "外れ"), "signed": pr, "errors": [a, b], "D": D_T4}
    es = [e(("M1", "T6", n, T5_STEPS)) for n in T5_NS]
    if any(x is None for x in es):
        w["T-5"] = w["T-6"] = {"word": "確かめられない（本が欠けているか無効）"}
    elif min(es) < DEGEN:
        w["T-5"] = w["T-6"] = {"word": "確かめられない（退化）", "errors": es}
    else:
        sl = [math.log(es[i] / es[i + 1]) / math.log(T5_NS[i + 1] / T5_NS[i]) for i in (0, 1)]
        ro = ROUND_PER_STEP * T5_STEPS / es[-1]
        rt = [x / D_T6[n] for x, n in zip(es, T5_NS)]
        if ro > LINES["roundoff"]:
            w["T-6"] = {"word": "確かめられない（丸めの前提）", "errors": es, "roundoff": ro}
        else:
            w["T-6"] = {"word": "当たり" if all(LINES["T-6"][0] <= x <= LINES["T-6"][1] for x in rt) else "外れ",
                        "errors": es, "over_D": rt, "roundoff": ro,
                        "components": [[r[("M1", "T6", n, T5_STEPS)]["error_u"], r[("M1", "T6", n, T5_STEPS)]["error_v"]]
                                       for n in T5_NS]}
        if w["T-4"]["word"] != "当たり":
            w["T-5"] = {"word": "確かめられない（前提）", "slopes": sl}
        else:
            w["T-5"] = {"word": "当たり" if all(LINES["T-5"][0] <= x <= LINES["T-5"][1] for x in sl) else "外れ",
                        "slopes": sl, "D": D_T5}
    fs = []
    for s in T7_STEPS:
        k = ("M1", "T6", T7_N, s)
        p = os.path.join(outdir, name(k)) + ".npz"
        fs.append(np.load(p) if (os.path.exists(p) and k not in bad) else None)
    if any(f is None for f in fs):
        w["T-7"] = {"word": "確かめられない（本が欠けているか無効）"}
    else:
        d = [max(float(np.abs(fs[i][c] - fs[i + 1][c]).max()) for c in ("u", "v")) for i in range(3)]
        rt = [d[0] / d[1], d[1] / d[2]]
        w["T-7"] = {"word": "当たり" if all(LINES["T-7"][0] <= x <= LINES["T-7"][1] for x in rt) else "外れ",
                    "ratios": rt, "differences": d, "D": D_T7}
    w["T-9"] = t9_word([e(("M2", "T6", n, T9_STEPS)) for n in T9_NS], e(("M2", "T6") + T9_PREMISE))
    w["invalid"] = sorted(name(k) for k in bad)
    w["missing"] = miss
    w["errors"] = {name(k): {x: j[x] for x in ("error", "error_u", "error_v", "div_max", "mom_max")} for k, j in r.items()}
    return w


def t9_word(es, ep):
    """T-9 (M2, the run): es = e(N) at 65536 steps for N = 32, 48, 64; ep = e(64, 32768). None = missing or invalid."""
    L = LINES["T-9"]
    if any(x is None for x in es) or ep is None:
        return {"word": "確かめられない（本が欠けているか無効）"}
    if min(es) < DEGEN:
        return {"word": "確かめられない（退化）", "errors": es}
    pr = (ep - es[-1]) / es[-1]
    ro = ROUND_PER_STEP * T9_STEPS / es[-1]
    sl = [math.log(es[i] / es[i + 1]) / math.log(T9_NS[i + 1] / T9_NS[i]) for i in (0, 1)]
    rt = [x / D_T9[n] for x, n in zip(es, T9_NS)]
    out = {"errors": es, "premise_signed": pr, "roundoff": ro, "slopes": sl, "over_D": rt, "D": {str(k): v for k, v in D_T9.items()}}   # str keys (JSON)
    if abs(pr) > L["premise"]:
        out["word"] = "確かめられない（前提：時間の誤差）"
    elif ro > LINES["roundoff"]:
        out["word"] = "読めない（前提：丸めの積もり）"
    else:
        ok = all(L["slope"][0] <= x <= L["slope"][1] for x in sl) and all(L["ratio"][0] <= x <= L["ratio"][1] for x in rt)
        out["word"] = "当たり" if ok else "外れ"
    return out


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (["--tools"], ["--smoke"]):
        ok, _ = tools()
        if argv[0] == "--smoke" and all(ok.values()):
            for k in runs()[:1]:
                print("SMOKE %s %s" % (name(k), {x: y for x, y in run(k[2], 64, k[0], k[1]).items() if x != "field"}))
        return 0 if all(ok.values()) else 1
    outdir, out = argv[0], argv[1]
    if os.path.isdir(outdir) and os.listdir(outdir):
        print("stage=stopped (outdir not empty)", flush=True)
        return 1
    os.makedirs(outdir, exist_ok=True)
    ok, info = tools()
    if not all(ok.values()):
        json.dump({"tools": ok, "tools_info": info, "word": "読まない（道具の行）"}, open(out, "w"), ensure_ascii=False,
                  default=str, indent=1)
        print("stage=stopped (tools)", flush=True)
        return 1
    t1, t2, t8 = t1_rows(), t2_rows(), t8_rows()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
        list(ex.map(_do, [(outdir, k) for k in sorted(runs(), key=lambda k: -k[2] ** 2 * k[3])]))
    w = words(outdir)
    w["T-1"] = t1_word(t1)
    w["T-2"] = t2_word(t2)
    w["T-8"] = t8_word(t8)
    res = {"tools": ok, "tools_info": info, "words": w, "T1_rows": {str(k): v for k, v in t1.items()},
           "T2_rows": {str(k): v for k, v in t2.items()}, "T8_rows": t8, "pred": PRED, "lines": LINES, "U": U0,
           "nu": NU, "T": T_END,
           "note": "輸送の作用素の組み立て（原始関数 → CCD の D1 → 流束の差）は、門が機械で読む物ではない（道具の行 K1・K2 で確かめる）"}
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, w[k]["word"]) for k in sorted(w) if isinstance(w[k], dict) and "word" in w[k]),
          flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
