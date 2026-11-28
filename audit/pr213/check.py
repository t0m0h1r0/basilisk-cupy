"""#213：修正の前（main）と後で、conserving_predict でない経路がビット一致か、壁の配置の反復の回数。"""
import math, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS
for kw in (dict(conserving=True), dict(conserving=True, conserving_predict=True), dict(conserving=False)):
    n = 32
    ns = CenteredNS(CartesianGrid((n, n)), tolerance=1e-10, mu=1e-3, tangential={"top": Dirichlet(1.0)})
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    TwoPhase(ns, CellField.from_interior(ns.grid, (Y < 0.5 + 0.1 * np.cos(math.pi * X)).astype(float), BoundaryConditions()),
             rho1=1.0, rho2=1e-3, mu1=1e-3, mu2=1e-5, **kw)
    ns.u[0].interior = np.sin(math.pi * X) ** 2 * np.sin(2 * math.pi * Y)
    ns.u[1].interior = -np.sin(2 * math.pi * X) * np.sin(math.pi * Y) ** 2
    ns.DT = 0.25 / n
    ns.start()
    it = []
    for _ in range(20):
        ns.step()
        it.append(ns.mgpf.i)
    np.save(sys.argv[1] + "_%d%d.npy" % (kw["conserving"], kw.get("conserving_predict", False)), np.stack([ns.u[0].interior, ns.u[1].interior]))
    print(kw, "mgpf max %d mean %.1f" % (max(it), np.mean(it)), "|u|max %.3f" % np.abs(ns.u[0].interior).max())
