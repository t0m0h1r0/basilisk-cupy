"""E (QA) of PR #276 (c5a73aa): the drift |U| (mean velocity) that a cell-wise uniform perturbation of amplitude eps
puts in at t = 0 (uniform density, before projection): the premise (2) asks m_1 >= 30 n0 for each quantity."""
import numpy as np
for n in (32, 64):
    r = []
    for s in range(1000):
        du = 2 * np.random.default_rng(s).random((2, n, n)) - 1     # x eps
        r.append((np.linalg.norm(du.mean(axis=(1, 2))), np.abs(du).max()))
    a = np.array(r)
    print("N=%d: median |mean| / eps = %.3g, max |du| / eps = %.3g, ratio %.0f" % (n, np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 1]) / np.median(a[:, 0])))
d = 2 * np.random.default_rng(20261129).random((2, 32, 64 // 2)) - 1
print("the fixed seed 20261129, N=32: |mean| / eps = %.3g" % np.linalg.norm((2 * np.random.default_rng(20261129).random((2, 32, 32)) - 1).mean(axis=(1, 2))))
print("== mass-weighted as U = sum(rho u)/sum(rho): drop of radius 0.2 (rho 1) in rho 1e-3, N cells")
for n in (32, 64):
    x = (np.arange(n) + 0.5) / n
    rho = np.where((x[:, None] - 0.5) ** 2 + (x[None, :] - 0.5) ** 2 < 0.04, 1.0, 1e-3)
    m = [np.linalg.norm(((2 * np.random.default_rng(s).random((2, n, n)) - 1) * rho).sum(axis=(1, 2)) / rho.sum()) for s in range(1000)]
    print("N=%d: median drift / eps = %.3g (eps/%.0f)" % (n, np.median(m), 1 / np.median(m)))
