"""#252 の草案 第 3 版の J1：d <= 2 ||M^-1|| ||r|| は、同じ M で d と r を作るので、どんな x でも成り立つ（確認）。
系は audit/i252c の spec.py と同じ（N = 16、密度比 1000）。 PYTHONPATH=. python audit/i252d/tautology.py"""
import contextlib
import io
import warnings

import numpy as np

warnings.filterwarnings("ignore")
ns = {}
src = open("audit/i252c/spec.py").read().split("rng = np.random")[0]
exec(compile(src, "spec", "exec"), ns)
p, grab, CAP = ns["p"], ns["grab"], ns["CAP"]
from basilisk_cupy import FaceField  # noqa: E402

N = p.N
CAP.clear()
with contextlib.redirect_stdout(io.StringIO()):
    p.run(steps=2)
u, mus, rho, dt = CAP[-1]
M = p.matrix(u, FaceField(u.grid, mus, "mu"), rho, dt)[0]
b = np.concatenate([np.array(c.interior).ravel() for c in u])
xs = np.linalg.solve(M, b)
ninv = np.abs(np.linalg.inv(M)).sum(1).max()
rng = np.random.default_rng(0)
for label, x in (("x = 0", np.zeros_like(b)), ("x = random", 100 * rng.standard_normal(b.size)),
                 ("x = x* x 2 (wrong answer)", 2 * xs), ("x = x* + 1", xs + 1.0)):
    r = b - M @ x
    d, L = np.abs(x - xs).max(), 2 * ninv * np.abs(r).max()
    print("%-26s d %.3e  L = 2 ||M^-1|| ||r|| %.3e  J1 (d <= L): %s   independent residual %.3e (tolerance 1e-10)" %
          (label, d, L, d <= L, np.abs(r).max()))
