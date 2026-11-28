"""同じ配置を移植の非保存形（CenteredNS の既定の step）で。壁の面の法線の速度と反復の回数。"""
import math
import numpy as np
from basilisk_cupy import CartesianGrid
from basilisk_cupy.time.basilisk_centered import CenteredNS
from basilisk_cupy.terms.convection import bcg
import basilisk_cupy.time.basilisk_centered as B
for walls_given in (False, True):
    for tol in (1e-6,):
        n = 32
        ns = CenteredNS(CartesianGrid((n, n)), periodic=(0,), tolerance=tol, uf_normal={"bottom": 0.0, "top": 0.0} if walls_given else None)
        x = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(x, x, indexing="ij")
        ns.u[0].interior = np.sin(2 * math.pi * X) * np.sin(math.pi * Y)
        ns.u[1].interior = np.cos(2 * math.pi * X) * np.sin(math.pi * Y) ** 2
        ns.DT = 0.4 / n
        seen = []
        orig = B.prediction
        def spy(u, g, dt):
            uf = orig(u, g, dt)
            seen.append(float(np.abs(uf[1][:, [0, -1]]).max()))
            return uf
        B.prediction = spy
        ns.start()
        for i in range(1, 7):
            ns.step()
            print("uf_normal=%d step %d dt %.5g iters mgp %d mgpf %d  wall |uf.n| after prediction %.3e, after step %.3e"
                  % (walls_given, i, ns.clock.dt, ns.mgp.i, ns.mgpf.i, seen[-1], float(np.abs(ns.uf[1][:, [0, -1]]).max())))
        B.prediction = orig
