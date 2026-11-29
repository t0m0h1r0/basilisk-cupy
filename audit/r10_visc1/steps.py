"""監修：design/168 R10 の Poiseuille（共通の圧力勾配、μ₁ = 1）を、cases.r0_eval.layers の設定のまま 8 ステップだけ流し、
各ステップの max|u_x| と Δt を出す（発散するとループが終わらないため）。
usage: PYTHONPATH=. OMP_NUM_THREADS=1 python audit/r10_visc1/steps.py"""
import warnings

import numpy as np

from basilisk_cupy.time.basilisk_centered import CenteredNS
from cases import r0_eval as E

warnings.filterwarnings("ignore")


class Stop(Exception):
    pass


orig = CenteredNS.step
LOG = []


def step(self, *a, **k):
    orig(self, *a, **k)
    LOG.append((float(np.abs(np.asarray(self.u[0].interior)).max()), float(self.clock.dt)))
    if len(LOG) >= 8:
        raise Stop("stop")


CenteredNS.step = step
for ratio in ((1000.0, 1.0), (1000.0, 55.0), (100.0, 1.0), (1.0, 1.0)):
    for pos in ("face", "centre", "0.3h"):
        for n in (16, 32):
            LOG.clear()
            E.layers(kind="poiseuille", n=n, ratio=ratio, position=pos, mu1=1.0, drive="force")
            print("ratio %-14s %-6s N %-3d max|u_x| steps 1..8: %s" %
                  (ratio, pos, n, " ".join("%.2e" % u for u, _ in LOG)), flush=True)
