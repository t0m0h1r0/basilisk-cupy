"""監修：design/178 の改訂（PR #238）の「B-1 を reduced の位置だけに使う」を、表面張力と reduced の重力の両方がある
静止した平らな界面で試す。移植は 2 つのポテンシャルを 1 つの φ に足してから面の力を作る（two_phase._interfacial_force）。
界面の 1 セル上に薄片 f = 1e-20 を 1 つ置く。厳密解は静止。構成：current（両方 f）、position-only（D の改訂：位置だけ c̃）、
both（両方 c̃）。usage: PYTHONPATH=. python audit/d238/sum.py"""
import numpy as np
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.boundary import Neumann, Periodic
from basilisk_cupy.interface.curvature import curvature
from basilisk_cupy.interface.heights import NODATA, position
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

EPS = 1e-10


def clean(c):
    return np.where(c <= EPS, 0.0, np.where(c >= 1.0 - EPS, 1.0, c))


def run(mode, sliver, gravity=True, tension=True, steps=20, n=32):
    h = 1.0 / n
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0}, tolerance=1e-12)
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    yi = 0.5 + 0.3 * h
    f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
    j = int(yi / h) + 1
    if sliver:
        f0[n // 2, j] = 1e-20
    tp = TwoPhase(ns, CellField.from_interior(grid, f0.copy(), bc), rho1=1.0, rho2=1e-3, conserving=True)
    if tension:
        tp.add_surface_tension(1.0)
        if mode == "both":
            tp.potentials[-1] = lambda t: curvature(clean(np.asarray(t.f.interior)), t.f.bc, t.f.grid, t.sigma)
    if gravity:
        tp.add_reduced_gravity(G=(0.0, -10.0), Z=(0.0, 0.0))
        if mode in ("position-only", "both"):
            G1 = ((tp.rho2 - tp.rho1) * 0.0, (tp.rho2 - tp.rho1) * -10.0)
            tp.potentials[-1] = lambda t: position(clean(np.asarray(t.f.interior)), t.f.bc, t.f.grid, G1, (0.0, 0.0))
    ns.DT = 0.5 * h
    ns.start()
    first = None
    umax = 0.0
    for s in range(steps):
        ns.step()
        u = float(max(np.abs(c.interior).max() for c in ns.u.components))
        first = u if first is None else first
        umax = max(umax, u)
    return first, umax


for gravity, tension, label in ((True, True, "gravity + tension"), (True, False, "gravity only"), (False, True, "tension only")):
    print("--", label)
    for sliver in (False, True):
        for mode in ("current", "position-only", "both"):
            a, b = run(mode, sliver, gravity, tension)
            print("   sliver %-5s %-14s max|u| after step 1: %.2e   over 20 steps: %.2e" % (sliver, mode, a, b))
