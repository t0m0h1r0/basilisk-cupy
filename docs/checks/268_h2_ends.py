"""#268 H2 (audit, docs/notes/160): banded T on an interval with free end weights.
Run: python docs/checks/268_h2_ends.py   (numpy only)"""
import numpy as np

def solve(n, band, endw, free_w, adj2):
    idx = [(f, g) for f in range(n) for g in range(n) if abs(f - g) <= band or (f < endw and g < endw + band) or (f >= n - endw and g >= n - endw - band)]
    wvar = [g for g in range(n) if free_w and (g < endw or g >= n - endw)]
    nv = len(idx) + len(wvar)
    rows, rhs = [], []
    def eq(coeff, b):
        r = np.zeros(nv)
        for k, c in coeff.items():
            r[k] += c
        rows.append(r); rhs.append(b)
    for f in range(n):
        ks = [k for k, (a, b) in enumerate(idx) if a == f]
        eq({k: 1.0 for k in ks}, 0.0)
        eq({k: idx[k][1] - f for k in ks}, 0.0)
        eq({k: (idx[k][1] - f) ** 2 for k in ks}, -1.0 / 12.0)
    for g in range(n):
        ks = [k for k, (a, b) in enumerate(idx) if b == g]
        c = {k: 1.0 for k in ks}
        if g in wvar:
            c[len(idx) + wvar.index(g)] = -1.0           # sum_f N_fg - (w_g - 1) = 0
        eq(c, 0.0)
        if adj2:
            eq({k: idx[k][0] - g for k in ks}, 0.0)
    A, b = np.array(rows), np.array(rhs)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    w = np.ones(n)
    for i, g in enumerate(wvar):
        w[g] = 1.0 + x[len(idx) + i]
    return np.abs(A @ x - b).max(), w

for adj2 in (False, True):
    for free_w in (False, True):
        for n in (40, 80):
            res, w = solve(n, 1, 4, free_w, adj2)
            d = np.arange(n)
            m1 = ((w - 1)[: n // 2] * (d[: n // 2] + 0.5)).sum()
            print(f"adjoint2nd={adj2!s:5s} free_weights={free_w!s:5s} n={n}: residual {res:.1e}  weights at the end "
                  f"{np.round(w[:4], 4).tolist()}  sum(w-1) {(w - 1).sum():+.1e}  half 1st moment {m1:+.5f} (1/24={1/24:.5f})")

# --- general end blocks: free diagonal weights on both sides, wider closure, end rows free in the second moment -------
def solve_general(n, band, endw, adj2):
    idx = [(f, g) for f in range(n) for g in range(n) if abs(f - g) <= band or (f < endw and g < endw + band) or (f >= n - endw and g >= n - endw - band)]
    ends = [i for i in range(n) if i < endw or i >= n - endw]
    nv = len(idx) + 2 * len(ends); hi = lambda g: len(idx) + ends.index(g); ki = lambda f: len(idx) + len(ends) + ends.index(f)
    rows, rhs = [], []
    def eq(c, b):
        r = np.zeros(nv)
        for k, v in c.items():
            r[k] += v
        rows.append(r); rhs.append(b)
    x = np.arange(n) - (n - 1) / 2
    for f in range(n):                       # A = K T: row f of A has sum k_f, first moment k_f x_f
        ks = [i for i, (a, b) in enumerate(idx) if a == f]
        for power, in_end in ((0, True), (1, True), (2, False)):
            if power == 2 and f in ends:
                continue
            c = {i: float(x[idx[i][1]] ** power) for i in ks}
            val = x[f] ** power - (1 / 12 if power == 2 else 0)
            if f in ends:
                c[ki(f)] = c.get(ki(f), 0) - val; eq(c, 0.0)
            else:
                eq(c, val)
    for g in range(n):                       # A^t 1 = h, A^t x = h x
        ks = [i for i, (a, b) in enumerate(idx) if b == g]
        for power in ((0, 1) if adj2 else (0,)):
            c = {i: float(x[idx[i][0]] ** power) for i in ks}
            if g in ends:
                c[hi(g)] = -x[g] ** power; eq(c, 0.0)
            else:
                eq(c, float(x[g] ** power))
    A, b = np.array(rows), np.array(rhs)
    x0 = np.zeros(nv)                                    # start from identity: T = I, h = k = 1
    for i, (f, g) in enumerate(idx):
        x0[i] = 1.0 if f == g else 0.0
    x0[len(idx):] = 1.0
    sol = x0 + np.linalg.lstsq(A, b - A @ x0, rcond=None)[0]      # minimum-norm change from identity
    h = np.array([sol[hi(g)] for g in ends]); k = np.array([sol[ki(g)] for g in ends])
    # end rows: second moment of T = K^-1 A (the theorem needs it bounded), and E = H - K
    mu = []
    for f in ends:
        kf = sol[ki(f)]
        mu.append(sum(sol[i] / kf * x[g] ** 2 for i, (a, g) in enumerate(idx) if a == f) - x[f] ** 2)
    return np.abs(A @ sol - b).max(), np.abs(sol - x0).max(), h, k, np.abs(mu).max(), np.abs(h - k).max()

for adj2 in (False, True):
    for n in (24, 48, 96, 192):
        res, big, h, k, mu, E = solve_general(n, 2, 6, adj2)
        print(f"adj2={adj2} n={n}: residual {res:.1e} max|end mu| {mu:.3g}  max|h-k| {E:.3g}  max change {big:.3g}")
