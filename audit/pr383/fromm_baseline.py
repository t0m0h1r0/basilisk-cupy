"""Audit (PR #383): the (d) and (b1) tests of design/checks/180_models.py with the Fromm base added.
    python -I fromm_baseline.py <tree with design/checks/180_models.py>
"""
import sys, importlib.util, itertools
import numpy as np
s = importlib.util.spec_from_file_location("mm", sys.argv[1] + "/design/checks/180_models.py"); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
orig = M.swept
def swept(w, C, kind):
    if kind == "Fromm":   # linear profile, centred slope: the swept average minus w_i
        return 0.25 * (1.0 - C) * (np.roll(w, -1) - np.roll(w, 1))
    return orig(w, C, kind)
M.swept = swept
n, C = 64, 0.25; h = 1.0 / n; eye = np.eye(n)
for kind in ("N3", "Fromm"):
    for lim in ("iiiL", "ivL"):
        for form, off in itertools.product(("dual", "geo"), (0.0, 0.3)):
            res = []
            for ratio in (1.0, 1e3, 1e6):
                a, b = (8 + off) * h, (24 + off) * h
                m0 = M.masses(n, ratio, C, form, a, b)[0]; P = eye.copy(); worst = 0.0
                for _ in range(256):
                    mm, out = M.masses(n, ratio, C, form, a, b)
                    A = np.column_stack([M.step(eye[:, j], mm, out, C, kind, lim, ratio)[0] for j in range(n)])
                    P = A @ P
                    worst = max(worst, np.linalg.norm(np.sqrt(mm - out + np.roll(out, 1))[:, None] * P / np.sqrt(m0)[None, :], 2))
                    a, b = a + C * h, b + C * h
                    if a >= 1.0: a, b = a - 1.0, b - 1.0
                res.append((worst, float(np.abs(np.linalg.eigvals(P)).max()) ** (1 / 256)))
            hit = res[2][0] >= 2 * res[1][0] or res[1][0] > 2 * res[0][0] or res[2][0] > 2 * res[0][0]
            print("%-5s %-4s %-4s off %-3g norm %.3f / %.3f / %.3f  radius(1e6) %.6f  %s" % (kind, lim, form, off, res[0][0], res[1][0], res[2][0], res[2][1], "hit" if hit else "-"), flush=True)

print("(b1) Fromm")
n = 64; h = 1.0 / n; noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
for form in ("dual", "geo"):
    vals = {}
    for ratio in (1.0, 1e3, 1e6):
        for lim in ("iii", "iv"):
            vals[(ratio, lim)] = max(M.run2p(n, ratio, C, form, "Fromm", lim, int(30 / C), (8 + off) * h, (24 + off) * h, lambda x: np.sin(2 * np.pi * x) + noise)[0] for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)))
    print(form, {l: [round(float(vals[(r, l)]), 5) for r in (1.0, 1e3, 1e6)] for l in ("iii", "iv")})
