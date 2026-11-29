"""監修：design/180 の E1b の擾乱（波長 2・3・4 セル）が、S1 + 放物線の不安定な波数を含むか。
  python audit/d180c/e1b_modes.py"""
import numpy as np


def g(tx, ty, C):
    def lam(t):
        f = 1 + (np.exp(1j * t) - np.exp(-1j * t)) / 4 + (np.exp(1j * t) - 2 + np.exp(-1j * t)) / 12
        return C * (1 - np.exp(-1j * t)) * f
    z = lam(tx) + lam(ty)
    return np.abs(1 - z + z * z / 2)


m = 2 * np.pi * np.arange(-32, 33) / 64
M1, M2 = np.meshgrid(m, m, indexing="ij")
for C in (0.45, 0.5):
    G = g(M1, M2, C)
    i, j = np.unravel_index(G.argmax(), G.shape)
    print("C %.2f: largest |g| on the N = 64 modes %.6f at wavelengths %.1f, %.1f cells (x%.2e in 1000 steps)" %
          (C, G.max(), 2 * np.pi / abs(m[i]), 2 * np.pi / abs(m[j]), G.max() ** 1000))
    vals = [0, np.pi, 2 * np.pi / 3, -2 * np.pi / 3, np.pi / 2, -np.pi / 2]
    best = max(float(g(a, b, C)) for a in vals for b in vals)
    print("        largest |g| among wavelengths 2, 3, 4 cells (or uniform in one direction): %.6f" % best)
