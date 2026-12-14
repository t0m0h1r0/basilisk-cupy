"""Usage: python prototypes/g1/wall_t6_resid.py <the run commit's worktree> <out.json>
F #145 7457530894 (the floor): the stage solve's residual at the largest grid beside the error -- the run commit's
code (imported from the run worktree), N = 256, b = GAM * T/16384, x modes 0, 1, N/4, N/2, a random (u, v) right side:
|A x - r| / |r| with A rebuilt here exactly as wall_t6.build writes it and x = the inverse the run uses."""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from prototypes.g1 import wall_t6 as W
from prototypes.g1.periodic import GAM, NU, T_END
out = {}
n = 256
b = GAM * T_END / 16384
for form in ("C10", "L", "C5"):
    inv, _ = W.build(n, b, form)
    X = W.x_symbols(n)
    Dy, Gy, Luy, Lvy, _, _ = W.y_ops(n, form)
    m = n - 1
    rng = np.random.default_rng(0)
    worst = 0.0
    for kx in (0, 1, n // 4, n // 2):
        Au = (1 - b * NU * X["Lx"][kx]) * np.eye(n) - b * NU * Luy
        Av = (1 - b * NU * X["Lx"][kx]) * np.eye(m) - b * NU * Lvy
        Cu = X["Dx"][kx] * X["Tx"][kx] * np.eye(n)
        A = np.zeros((3 * n, 3 * n), complex)
        A[:n, :n] = Au
        A[n:2 * n - 1, n:2 * n - 1] = Av
        A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * np.vstack([-np.conj(Cu).T, Gy])
        A[2 * n - 1:3 * n - 1, :2 * n - 1] = np.hstack([Cu, Dy])
        if kx == 0:
            A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0
            A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0
        else:
            A[3 * n - 1, 3 * n - 1] = 1.0
        r = np.r_[rng.standard_normal(2 * n - 1), np.zeros(n + 1)]
        x = inv[kx] @ r
        worst = max(worst, float(np.abs(A @ x - r).max() / np.abs(r).max()))
    out[form] = worst
    print(form, "%.2e" % worst, flush=True)
json.dump(out, open(sys.argv[2], "w"))
