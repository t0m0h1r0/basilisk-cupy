"""模型の定常解をライブラリの演算子に入れて、どの式が合わないかを分ける。
  (m) 運動量：(1 - tau nu L) U = U + tau g（ライブラリの viscosity の残差）、(g) g = centered_gradient(p) と模型の C G、
  (c) 拘束：div[I(U - tau g) + 0 - tau grad p]（ライブラリの面の補間と壁の条件）。
  PYTHONPATH=. python audit/d240v3/residual.py <npz>"""
import sys
import warnings

import numpy as np

from basilisk_cupy.boundary import Dirichlet
from basilisk_cupy.grid.cartesian import CartesianGrid
from basilisk_cupy.linear.viscosity import ViscosityProblem
from basilisk_cupy.time.basilisk_centered import CenteredNS

warnings.filterwarnings("ignore")
D = np.load(sys.argv[1])
n, nu, cfl = 32, 0.1, 0.5
h = 1.0 / n
tau = cfl * h
grid = CartesianGrid((n, n))
walls = ("left", "right", "bottom", "top")
ns = CenteredNS(grid, uf_normal={w: 0.0 for w in walls},
                tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                            "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-12, mu=nu, stokes=True)
ns.DT = tau
key = "%g_%d_%g" % (nu, n, cfl)
U, V, P = D["u_" + key], D["v_" + key], D["p_" + key]
ns.u[0].interior, ns.u[1].interior = U, V
ns.u.fill_ghosts()
ns.p.interior = P
ns.p.fill_ghosts()
ns.start(events=[])
ns.u[0].interior, ns.u[1].interior = U, V
ns.u.fill_ghosts()
ns.p.interior = P
ns.p.fill_ghosts()
ns.centered_gradient()
for c in ns.u:
    print("cell velocity BC:", c.name, {(a, s): type(c.bc.get(a, s)).__name__ for a in (0, 1) for s in (0, 1)})
g = [np.asarray(c.interior) for c in ns.g]
# model C G
gx = np.zeros((n + 1, n))
gx[1:n] = -(P[1:] - P[:-1]) / h
gy = np.zeros((n, n + 1))
gy[:, 1:n] = -(P[:, 1:] - P[:, :-1]) / h
mg = [0.5 * (gx[1:] + gx[:-1]), 0.5 * (gy[:, 1:] + gy[:, :-1])]
print("g: max |library - model| %.2e (max |g| %.2e)" % (max(np.abs(a - b).max() for a, b in zip(g, mg)), np.abs(mg[0]).max()))
pr = ViscosityProblem(ns.u, ns.mu, ns.rho, tau)
b = [np.array(U + tau * mg[0], order="C"), np.array(V + tau * mg[1], order="C")]
res = [np.zeros((n, n)) for _ in range(2)]
pr.residual(list(ns.u), b, res)
for i, name in enumerate("uv"):
    r = res[i] / tau
    print("momentum residual %s / tau: max %.2e   interior (2 cells from walls) %.2e   |nu lap u| scale %.2e" %
          (name, np.abs(r).max(), np.abs(r[2:-2, 2:-2]).max(), np.abs(mg[0]).max()))
# constraint with the library's face interpolation
u2 = [U - tau * mg[0], V - tau * mg[1]]
for k, c in enumerate(ns.u):
    c.interior = u2[k]
ns.u.fill_ghosts()
ufx = np.asarray(ns.ops.interp_f(ns.u[0], 0)).copy()
ufy = np.asarray(ns.ops.interp_f(ns.u[1], 1)).copy()
ufx[0] = ufx[-1] = 0.0
ufy[:, 0] = ufy[:, -1] = 0.0
ufx += tau * gx
ufy += tau * gy
div = (ufx[1:] - ufx[:-1]) / h + (ufy[:, 1:] - ufy[:, :-1]) / h
print("constraint: max |div| %.2e" % np.abs(div).max())
