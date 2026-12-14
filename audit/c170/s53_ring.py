"""B 7683647419：D の順 187 の空間の次数の要の升目の、C の自前の実装（読み方は s53_prereg.md）。"""
import math, sys
import numpy as np
from scipy.integrate import solve_ivp
TWO_PI = 2 * math.pi
def band_edges(N, phi, t, W):
    h = 1.0 / N
    xb = (N // 4 + phi) * h + t
    return xb, xb + W * h
def width_cells(N):
    return 5.5 * N / 16 if (5.5 * N / 16) % 1 == 0.5 else math.floor(5.5 * N / 16) + 0.5 if abs(math.floor(5.5 * N / 16) + 0.5 - 5.5 * N / 16) <= 0.5 else math.ceil(5.5 * N / 16) + 0.5
def mass(N, rho, xb, xf):
    h = 1.0 / N; a = np.arange(N) * h; b = a + h
    ov = np.maximum(0.0, np.minimum(b, xf) - np.maximum(a, xb))
    return h + (rho - 1.0) * ov
def rho_int_sin(N, rho, xb, xf, shift):
    """∫_{セル} ρ sin 2π(x − shift) dx と ∫_{セル} ρ dx。原始関数 −cos 2π(x − shift)/(2π)。"""
    h = 1.0 / N; a = np.arange(N) * h; b = a + h
    P = lambda x: -np.cos(TWO_PI * (x - shift)) / TWO_PI
    num = P(b) - P(a)
    lo = np.maximum(a, xb); hi = np.minimum(b, xf); ok = hi > lo
    num = num + (rho - 1.0) * np.where(ok, P(np.where(ok, hi, lo)) - P(lo), 0.0)
    return num, mass(N, rho, xb, xf)
def solve(N, rho, phi, T=1.0 / 8, rtol=1e-11):
    h = 1.0 / N; W = width_cells(N)
    xb0, xf0 = band_edges(N, phi, 0.0, W)
    num, den = rho_int_sin(N, rho, xb0, xf0, 0.0); u = num / den
    # 面 i+½ ＝ (i+1) h。縁が面を通る時刻
    ev = []
    for xe in (xb0, xf0):
        j0 = math.ceil((xe) / h); 
        for j in range(j0, j0 + N):
            t = j * h - xe
            if 0 < t < T: ev.append(t)
    ts = [0.0] + sorted(set(ev)) + [T]
    for a_, b_ in zip(ts[:-1], ts[1:]):
        tm = 0.5 * (a_ + b_); xb, xf = band_edges(N, phi, tm, W)
        facepos = (np.arange(N) + 1) * h                       # 面 i+½ ＝ セル i の右
        Fo = np.where((facepos > xb) & (facepos < xf), rho, 1.0)   # F_{i+½}
        Fi = np.roll(Fo, 1)                                         # F_{i−½}
        def A(t):
            xbt, xft = band_edges(N, phi, t, W); m = mass(N, rho, xbt, xft)
            M = np.zeros((N, N)); idx = np.arange(N)
            M[idx, idx] = (-0.5 * Fi + 0.5 * Fo) / m
            M[idx, (idx - 1) % N] += 0.5 * Fi / m; M[idx, (idx + 1) % N] += -0.5 * Fo / m
            return M
        sol = solve_ivp(lambda t, y: A(t) @ y, (a_, b_), u, method="Radau", jac=lambda t, y: A(t), rtol=rtol, atol=1e-13)
        u = sol.y[:, -1]
    xbT, xfT = band_edges(N, phi, T, W)
    num, den = rho_int_sin(N, rho, xbT, xfT, T); uex = num / den
    m = den
    e = u - uex
    return math.sqrt(np.sum(m * e * e) / np.sum(m)), np.abs(e).max(), np.abs(e).max() / 1.0
if __name__ == "__main__":
    Ns = (16, 32, 64, 128, 256)
    for rho in (1.0, 1000.0):
        for phi in (0.2, 0.5, 0.8):
            res = {N: solve(N, rho, phi) for N in Ns}
            pm = [math.log2(res[N][0] / res[2 * N][0]) for N in Ns[:-1]]; pl = [math.log2(res[N][1] / res[2 * N][1]) for N in Ns[:-1]]
            print("rho %g phi %.1f：質量のノルム %s | p(16,32)…(128,256)：%s | 重みなしの L∞ %s | p：%s" % (rho, phi, " ".join("%.3e" % res[N][0] for N in Ns), " ".join("%.2f" % p for p in pm), " ".join("%.3e" % res[N][1] for N in Ns), " ".join("%.2f" % p for p in pl)), flush=True)
