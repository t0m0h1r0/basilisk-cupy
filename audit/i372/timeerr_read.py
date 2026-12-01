"""Read timeerr.py's fields: observed order, the estimators of the time error and the space error (E-6, nu = 0.05).

    python -I timeerr_read.py DIR_WITH_NPZ > timeerr.txt
Norm: max over cells/faces farther than 0.125 from the walls ("int") and over everything ("all").
"""
import sys

import numpy as np

D = sys.argv[1]
INV = (512, 1024, 2048, 4096, 8192)


def load(m, n, d, t):
    z = np.load("%s/%s_%d_%d.npz" % (D, m, n, d))
    return z["u_t%g" % t], z["v_t%g" % t]


def mask(m, n, shape):
    h = 1.0 / n
    ax = [(np.arange(s) * h if s == n + 1 else (np.arange(s) + 0.5) * h) for s in shape]
    X, Y = np.meshgrid(*ax, indexing="ij")
    return np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y)) >= 0.125 - 1e-12


def norm(m, n, e, interior):
    return max(float(np.abs(c[mask(m, n, c.shape)] if interior else c).max()) for c in e)


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


for m in ("current", "proto"):
    for n in (32, 64):
        for t in (0.5, 1.0):
            for interior in (True, False):
                E = {d: load(m, n, d, t) for d in INV}
                N = lambda e: norm(m, n, e, interior)
                diff = {d: N(sub(E[d], E[2 * d])) for d in INV[:-1]}
                p = [np.log2(diff[d] / diff[2 * d]) for d in INV[:-2]]
                # reference for dt -> 0: Richardson from the two smallest dt with the last observed order
                q = 2.0 ** max(p[-1], 0.5)
                ref = tuple(E[8192][k] + (E[8192][k] - E[4096][k]) / (q - 1) for k in range(2))
                true = {d: N(sub(E[d], ref)) for d in INV}
                print("%s n=%d t=%g %s | space(ref) %.3e | order %s" % (m, n, t, "int" if interior else "all", N(ref),
                                                                     " ".join("%.2f" % v for v in p)))
                for d in INV[:-1]:
                    nd = abs(N(E[d]) - N(E[2 * d]))
                    print("    1/%-5d total %.3e true-time %.3e (%.0f%% of space) | sol-diff %.3e | norm-diff %.3e"
                          % (d, N(E[d]), true[d], 100 * true[d] / N(ref), diff[d], nd))
